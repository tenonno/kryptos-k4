"""Experiment 1: Irregular Nulls / Rule-Based Skipping (Breaking 97-char Fixed Length).

Tests whether Kryptos K4 conceals a shorter true ciphertext via:
  - Part A: Deterministic non-crib-damaging skip/removal rules + periodic sub (p=1..20)
            and divisor-rectangle route/columnar transposition x periodic sub (p=1..12).
  - Part B: Arbitrary non-crib null scattering (n1+n2+n3 <= 15) x periodic sub (p=1..26)
            over all (phi1, phi2) x 6 modes, with forced-overlap analysis and 200 shuffled controls.
  - Part C: Specific-char / 1-char non-crib null removals yielding lengths 96, 95, 94, 92, 91, 90
            x full columnar permutations (w<=7 exhaustive, w>=8 keywords/representative)
            x periodic sub (p=2..12) x 6 modes x 2 cipher orders x 2 directions.

All three parts are validated first with planted synthetic positive tests (assert 100% recovery).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import (
    beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
    variant_beaufort_decrypt,
)
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import chi_squared_english, index_of_coincidence, monogram_log_likelihood

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
MODES: list[tuple[str, str]] = [
    ("STD", "vigenere"),
    ("STD", "beaufort"),
    ("STD", "variant"),
    ("KRY", "vigenere"),
    ("KRY", "beaufort"),
    ("KRY", "variant"),
]
CRIB_POS_SET: frozenset[int] = frozenset(CRIB_CHARS.keys())
CRIB1_START = 21
CRIB1_TEXT = CRIBS[21]  # EASTNORTHEAST (len 13)
CRIB2_START = 63
CRIB2_TEXT = CRIBS[63]  # BERLINCLOCK (len 11)

KEYWORDS_FOR_COLS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SANBORN", "SCHEIDT", "SHADOW", "LIGHT", "IQLUSION", "DESPARATLY",
    "UNDERGRUUND", "LANGLEY", "VIRGINIA", "WELTZEITUHR", "ALEXANDERPLATZ",
    "CARTER", "TUTANKHAMUN", "MAGNETIC", "COMPASS", "NORTHEAST", "CLOCKWORK",
    "ANTIPODES", "WEBSTER", "ENIGMA", "CIPHER", "DECODE", "SECRET",
    "BURIED", "SLOWLY", "QUAGMIRE", "VIGENERE", "BEAUFORT", "BERLIN",
    "CLOCK", "EAST", "NORTH", "LAYER", "TOMB", "EGYPT",
]


def encode_text(text: str, alpha_name: str) -> list[int]:
    idx = ALPHA_IDX[alpha_name]
    return [idx[ch] for ch in text]


def key_val_from_cp(c_val: int, p_val: int, variant: str) -> int:
    if variant == "vigenere":
        return (c_val - p_val) % 26
    if variant == "beaufort":
        return (c_val + p_val) % 26
    if variant == "variant":
        return (p_val - c_val) % 26
    raise ValueError(variant)


def pt_val_from_ck(c_val: int, k_val: int, variant: str) -> int:
    if variant == "vigenere":
        return (c_val - k_val) % 26
    if variant == "beaufort":
        return (k_val - c_val) % 26
    if variant == "variant":
        return (c_val + k_val) % 26
    raise ValueError(variant)


def ct_val_from_pk(p_val: int, k_val: int, variant: str) -> int:
    if variant == "vigenere":
        return (p_val + k_val) % 26
    if variant == "beaufort":
        return (k_val - p_val) % 26
    if variant == "variant":
        return (p_val - k_val) % 26
    raise ValueError(variant)


def apply_removal_mask(
    ct: str, removed: frozenset[int]
) -> tuple[str, list[tuple[int, str]], int, int, int]:
    """Remove indices in `removed` (must not intersect CRIB_POS_SET).

    Returns (reduced_ct, shifted_cribs, n1, n2, n3) where shifted_cribs is
    a list of 24 (new_pos, pt_char) tuples.
    """
    assert removed.isdisjoint(CRIB_POS_SET), "Removal mask intersects crib positions!"
    n1 = sum(1 for i in removed if i < CRIB1_START)
    n2 = sum(1 for i in removed if CRIB1_START + len(CRIB1_TEXT) <= i < CRIB2_START)
    n3 = sum(1 for i in removed if i >= CRIB2_START + len(CRIB2_TEXT))
    reduced_chars: list[str] = []
    shifted_cribs: list[tuple[int, str]] = []
    new_pos = 0
    for i, ch in enumerate(ct):
        if i in removed:
            continue
        reduced_chars.append(ch)
        if i in CRIB_CHARS:
            shifted_cribs.append((new_pos, CRIB_CHARS[i]))
        new_pos += 1
    assert len(shifted_cribs) == 24
    return "".join(reduced_chars), shifted_cribs, n1, n2, n3


def check_periodic_consistency(
    ct_vals: list[int],
    pt_vals: list[int],
    key_positions: list[int],
    period: int,
    variant: str,
) -> list[int | None] | None:
    """Return length-`period` key table if all 24 cribs are consistent, else None."""
    key_table: list[int | None] = [None] * period
    if variant == "vigenere":
        for c, p, pos in zip(ct_vals, pt_vals, key_positions):
            r = pos % period
            k = (c - p) % 26
            prev = key_table[r]
            if prev is None:
                key_table[r] = k
            elif prev != k:
                return None
    elif variant == "beaufort":
        for c, p, pos in zip(ct_vals, pt_vals, key_positions):
            r = pos % period
            k = (c + p) % 26
            prev = key_table[r]
            if prev is None:
                key_table[r] = k
            elif prev != k:
                return None
    else:
        for c, p, pos in zip(ct_vals, pt_vals, key_positions):
            r = pos % period
            k = (p - c) % 26
            prev = key_table[r]
            if prev is None:
                key_table[r] = k
            elif prev != k:
                return None
    return key_table


def evaluate_plaintext_stats(
    reduced_ct: str,
    crib_positions: list[tuple[int, str]],
    key_table: list[int | None],
    alpha_name: str,
    variant: str,
    perm_pt_to_ct: list[int] | None = None,
    cipher_order: str = "sub_then_trans",
) -> dict[str, Any]:
    """Decrypt reduced_ct using key_table and compute non-crib English statistics."""
    alpha = ALPHABETS[alpha_name]
    idx = ALPHA_IDX[alpha_name]
    p = len(key_table)
    L = len(reduced_ct)
    crib_pos_set = {pos for pos, _ in crib_positions}

    pt_chars: list[str] = []
    non_crib_known: list[str] = []
    for pt_pos in range(L):
        ct_pos = perm_pt_to_ct[pt_pos] if perm_pt_to_ct is not None else pt_pos
        k_pos = pt_pos if cipher_order == "sub_then_trans" else ct_pos
        k_val = key_table[k_pos % p]
        if k_val is None:
            pt_chars.append("?")
        else:
            c_val = idx[reduced_ct[ct_pos]]
            p_ch = alpha[pt_val_from_ck(c_val, k_val, variant)]
            pt_chars.append(p_ch)
            if pt_pos not in crib_pos_set:
                non_crib_known.append(p_ch)

    pt_full = "".join(pt_chars)
    non_crib_str = "".join(non_crib_known)
    # Verify cribs match 24/24
    for pos, expected in crib_positions:
        assert pt_full[pos] == expected, f"Crib mismatch at {pos}: {pt_full[pos]} != {expected}"

    key_str = "".join(alpha[k] if k is not None else "?" for k in key_table)
    return {
        "key": key_str,
        "known_key_slots": sum(1 for k in key_table if k is not None),
        "known_non_crib_chars": len(non_crib_str),
        "non_crib_ioc": round(index_of_coincidence(non_crib_str), 5) if len(non_crib_str) >= 2 else 0.0,
        "non_crib_chi2": round(chi_squared_english(non_crib_str), 2) if non_crib_str else None,
        "non_crib_ll": round(monogram_log_likelihood(non_crib_str), 4) if non_crib_str else None,
        "plaintext": pt_full,
    }


def keyword_to_col_order(keyword: str, w: int) -> tuple[int, ...]:
    """Derive a column reading order of length w from keyword."""
    s = (keyword.upper() + STD_ALPHABET * ((w // 26) + 2))[:w]
    indexed = sorted(range(w), key=lambda i: (s[i], i))
    return tuple(indexed)


def get_col_orders(w: int, exhaustive_limit: int = 7) -> list[tuple[int, ...]]:
    """Return all w! orders for w <= exhaustive_limit, else deduplicated keyword/rep orders."""
    if w <= exhaustive_limit:
        return list(permutations(range(w)))
    orders: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def add(o: tuple[int, ...]) -> None:
        if o not in seen:
            seen.add(o)
            orders.append(o)

    # Identity, reverse, cyclic shifts, reversed shifts, odd/even interleaves
    base = list(range(w))
    for shift in range(w):
        cyc = tuple(base[shift:] + base[:shift])
        add(cyc)
        add(tuple(reversed(cyc)))
    add(tuple(range(0, w, 2)) + tuple(range(1, w, 2)))
    add(tuple(range(1, w, 2)) + tuple(range(0, w, 2)))
    for kw in KEYWORDS_FOR_COLS:
        o = keyword_to_col_order(kw, w)
        add(o)
        add(tuple(reversed(o)))
        # Also inverse permutation
        inv = [0] * w
        for rank, c in enumerate(o):
            inv[c] = rank
        add(tuple(inv))
    return orders


def build_route_perms(R: int, C: int) -> list[tuple[str, list[int]]]:
    """Build standard route permutations perm[pt_pos] = ct_pos on an R x C grid."""
    L = R * C
    routes: list[tuple[str, list[int]]] = []

    def from_read_order(name: str, read_coords: list[tuple[int, int]]) -> None:
        # Plaintext written row-major (r*C + c), ciphertext read in `read_coords` order
        assert len(read_coords) == L
        perm = [0] * L
        for ct_pos, (r, c) in enumerate(read_coords):
            perm[r * C + c] = ct_pos
        routes.append((name, perm))
        # Also inverse: written in read_coords order, read row-major
        inv = [0] * L
        for pt_pos, ct_pos in enumerate(perm):
            inv[ct_pos] = pt_pos
        if inv != perm:
            routes.append((name + "_inv", inv))

    # 1. Column-major (transpose)
    from_read_order("col_major", [(r, c) for c in range(C) for r in range(R)])
    # 2. Column-major reverse cols
    from_read_order("col_major_rev", [(r, c) for c in range(C - 1, -1, -1) for r in range(R)])
    # 3. Row serpentine (boustrophedon)
    from_read_order(
        "row_serp",
        [(r, c) for r in range(R) for c in (range(C) if r % 2 == 0 else range(C - 1, -1, -1))],
    )
    # 4. Col serpentine
    from_read_order(
        "col_serp",
        [(r, c) for c in range(C) for r in (range(R) if c % 2 == 0 else range(R - 1, -1, -1))],
    )
    # 5. Rotations (90 CW, 90 CCW, 180)
    from_read_order("rot90_cw", [(r, c) for c in range(C) for r in range(R - 1, -1, -1)])
    from_read_order("rot90_ccw", [(r, c) for c in range(C - 1, -1, -1) for r in range(R)])
    from_read_order("rot180", [(r, c) for r in range(R - 1, -1, -1) for c in range(C - 1, -1, -1)])
    # 6. Spirals (CW inward, CCW inward)
    def spiral_cw() -> list[tuple[int, int]]:
        res: list[tuple[int, int]] = []
        top, bot, left, right = 0, R - 1, 0, C - 1
        while top <= bot and left <= right:
            for c in range(left, right + 1):
                res.append((top, c))
            top += 1
            for r in range(top, bot + 1):
                res.append((r, right))
            right -= 1
            if top <= bot:
                for c in range(right, left - 1, -1):
                    res.append((bot, c))
                bot -= 1
            if left <= right:
                for r in range(bot, top - 1, -1):
                    res.append((r, left))
                left += 1
        return res

    def spiral_ccw() -> list[tuple[int, int]]:
        res: list[tuple[int, int]] = []
        top, bot, left, right = 0, R - 1, 0, C - 1
        while top <= bot and left <= right:
            for r in range(top, bot + 1):
                res.append((r, left))
            left += 1
            for c in range(left, right + 1):
                res.append((bot, c))
            bot -= 1
            if left <= right:
                for r in range(bot, top - 1, -1):
                    res.append((r, right))
                right -= 1
            if top <= bot:
                for c in range(right, left - 1, -1):
                    res.append((top, c))
                top += 1
        return res

    cw = spiral_cw()
    ccw = spiral_ccw()
    from_read_order("spiral_cw_in", cw)
    from_read_order("spiral_cw_out", list(reversed(cw)))
    from_read_order("spiral_ccw_in", ccw)
    from_read_order("spiral_ccw_out", list(reversed(ccw)))

    # 7. Diagonals
    diag1 = [(r, s - r) for s in range(R + C - 1) for r in range(R) if 0 <= s - r < C]
    diag2 = [(r, C - 1 - (s - r)) for s in range(R + C - 1) for r in range(R) if 0 <= s - r < C]
    from_read_order("diag_tl_br", diag1)
    from_read_order("diag_tr_bl", diag2)

    # Deduplicate by perm tuple
    uniq: list[tuple[str, list[int]]] = []
    seen_p: set[tuple[int, ...]] = set()
    for name, p in routes:
        tp = tuple(p)
        if tp not in seen_p:
            seen_p.add(tp)
            uniq.append((name, p))
    return uniq


def columnar_perm(R: int, C: int, col_order: tuple[int, ...], direction: str) -> list[int]:
    """Return perm[pt_pos] = ct_pos for R x C columnar transposition."""
    L = R * C
    rank = [0] * C
    for idx, c in enumerate(col_order):
        rank[c] = idx
    perm = [0] * L
    if direction == "write_rows_read_cols":
        for r in range(R):
            base = r * C
            for c in range(C):
                perm[base + c] = rank[c] * R + r
    else:  # write_cols_read_rows (exact inverse)
        for r in range(R):
            base = r * C
            for c in range(C):
                perm[rank[c] * R + r] = base + c
    return perm


# =============================================================================
# PART A: Deterministic Rule-Based Skipping
# =============================================================================

def generate_part_a_rules(ct: str) -> list[tuple[frozenset[int], list[str]]]:
    """Generate all non-crib-damaging deterministic removal rules, deduplicated by mask."""
    L = len(ct)
    assert L == 97
    crib_ct_letters = {ct[i] for i in CRIB_POS_SET}
    disjoint_letters = sorted(set(STD_ALPHABET) - crib_ct_letters)

    mask_to_names: dict[frozenset[int], list[str]] = {}

    def register(name: str, indices: set[int]) -> None:
        if not indices or not indices.isdisjoint(CRIB_POS_SET):
            return
        if len(indices) > 25:
            return
        key = frozenset(indices)
        mask_to_names.setdefault(key, []).append(name)

    # 1a. Whole-CT removal of 1, 2, or 3 crib-disjoint letters
    pos_by_char: dict[str, set[int]] = {ch: set() for ch in STD_ALPHABET}
    noncrib_pos_by_char: dict[str, set[int]] = {ch: set() for ch in STD_ALPHABET}
    for i, ch in enumerate(ct):
        pos_by_char[ch].add(i)
        if i not in CRIB_POS_SET:
            noncrib_pos_by_char[ch].add(i)

    for ch in disjoint_letters:
        register(f"whole_drop_{ch}", pos_by_char[ch])
    for c1, c2 in combinations(disjoint_letters, 2):
        register(f"whole_drop_{c1}{c2}", pos_by_char[c1] | pos_by_char[c2])
    for c1, c2, c3 in combinations(disjoint_letters, 3):
        s = pos_by_char[c1] | pos_by_char[c2] | pos_by_char[c3]
        if len(s) <= 15:
            register(f"whole_drop_{c1}{c2}{c3}", s)

    # 1b. Non-crib-only removal of any 1 or 2 letters (all 26 letters)
    for ch in STD_ALPHABET:
        register(f"noncrib_drop_{ch}", noncrib_pos_by_char[ch])
    for c1, c2 in combinations(STD_ALPHABET, 2):
        s = noncrib_pos_by_char[c1] | noncrib_pos_by_char[c2]
        if len(s) <= 15:
            register(f"noncrib_drop_{c1}{c2}", s)

    # 2a. Trigger-letter rules: char immediately after/before trigger `ch`
    for ch in STD_ALPHABET:
        after = {i for i in range(1, L) if ct[i - 1] == ch}
        register(f"after_{ch}", after)
        before = {i for i in range(0, L - 1) if ct[i + 1] == ch}
        register(f"before_{ch}", before)

    # 2b. Consecutive double letters (non-crib only, plus whole-CT for specific double)
    double_2nd_noncrib = {i for i in range(1, L) if ct[i] == ct[i - 1] and i not in CRIB_POS_SET}
    double_1st_noncrib = {i - 1 for i in range(1, L) if ct[i] == ct[i - 1] and (i - 1) not in CRIB_POS_SET}
    register("noncrib_double_2nd", double_2nd_noncrib)
    register("noncrib_double_1st", double_1st_noncrib)
    for ch in STD_ALPHABET:
        d2 = {i for i in range(1, L) if ct[i] == ch and ct[i - 1] == ch}
        register(f"whole_double2nd_{ch}", d2)

    # 2c. Periodic arithmetic skip (i % k == r) not hitting cribs
    for k in range(2, 31):
        for r in range(k):
            idxs = {i for i in range(L) if i % k == r}
            register(f"arith_mod{k}_r{r}", idxs)

    # 2d. Prefix / suffix trim
    for k in range(1, 11):
        register(f"trim_start_{k}", set(range(k)))
        register(f"trim_end_{k}", set(range(L - k, L)))
    for k1 in range(1, 6):
        for k2 in range(1, 6):
            register(f"trim_both_{k1}_{k2}", set(range(k1)) | set(range(L - k2, L)))

    return sorted(mask_to_names.items(), key=lambda kv: (len(kv[0]), kv[1][0]))


def run_part_a_on_ct(
    ct: str,
    run_transpositions: bool = True,
    max_period_sub: int = 20,
    max_period_trans: int = 12,
) -> dict[str, Any]:
    rules = generate_part_a_rules(ct)
    sub_hits: list[dict[str, Any]] = []
    trans_hits: list[dict[str, Any]] = []
    sub_checks = 0
    trans_checks = 0
    trans_rule_count = 0

    # Pre-encode crib plaintexts for STD and KRY
    crib_pt_std = [ALPHA_IDX["STD"][CRIB_CHARS[i]] for i in sorted(CRIB_CHARS)]
    crib_pt_kry = [ALPHA_IDX["KRY"][CRIB_CHARS[i]] for i in sorted(CRIB_CHARS)]
    crib_pt_by_alpha = {"STD": crib_pt_std, "KRY": crib_pt_kry}

    for removed, names in rules:
        rc, shifted_cribs, n1, n2, n3 = apply_removal_mask(ct, removed)
        L = len(rc)
        rc_std = encode_text(rc, "STD")
        rc_kry = encode_text(rc, "KRY")
        rc_by_alpha = {"STD": rc_std, "KRY": rc_kry}

        shifted_pos = [pos for pos, _ in shifted_cribs]
        crib_ct_by_alpha = {
            "STD": [rc_std[pos] for pos in shifted_pos],
            "KRY": [rc_kry[pos] for pos in shifted_pos],
        }

        # A1: Pure periodic substitution p=1..max_period_sub x 6 modes
        for alpha_name, variant in MODES:
            c_vals = crib_ct_by_alpha[alpha_name]
            p_vals = crib_pt_by_alpha[alpha_name]
            for period in range(1, max_period_sub + 1):
                sub_checks += 1
                kt = check_periodic_consistency(c_vals, p_vals, shifted_pos, period, variant)
                if kt is not None:
                    stats = evaluate_plaintext_stats(
                        rc, shifted_cribs, kt, alpha_name, variant
                    )
                    sub_hits.append({
                        "rules": names[:3],
                        "removed_count": len(removed),
                        "reduced_len": L,
                        "n1_n2_n3": [n1, n2, n3],
                        "period": period,
                        "alphabet": alpha_name,
                        "variant": variant,
                        **stats,
                    })

        # A2: Divisor-rectangle route & columnar transpositions x periodic sub p=1..max_period_trans
        if not run_transpositions or len(removed) > 15:
            continue
        divisors = [(r, L // r) for r in range(2, L) if L % r == 0 and L // r >= 2]
        if not divisors:
            continue
        trans_rule_count += 1

        # Build both shifted and fixed crib targets (when L >= 74)
        crib_targets: list[tuple[str, list[tuple[int, str]], list[int]]] = [
            ("shifted", shifted_cribs, shifted_pos)
        ]
        if L >= 74:
            fixed_cribs = [(i, CRIB_CHARS[i]) for i in sorted(CRIB_CHARS)]
            fixed_pos = [i for i, _ in fixed_cribs]
            if fixed_pos != shifted_pos:
                crib_targets.append(("fixed", fixed_cribs, fixed_pos))

        for R, C in divisors:
            # Routes + representative columnar orders (full for C<=4, keywords/reps for C>=5)
            perms_to_test: list[tuple[str, list[int]]] = build_route_perms(R, C)
            col_orders = get_col_orders(C, exhaustive_limit=4)
            # Limit keyword orders in Part A to keep runtime tight (Part C does exhaustive w<=7)
            for co in col_orders[:20]:
                perms_to_test.append((f"col_{R}x{C}_{co}_rw", columnar_perm(R, C, co, "write_rows_read_cols")))
                perms_to_test.append((f"col_{R}x{C}_{co}_cw", columnar_perm(R, C, co, "write_cols_read_rows")))

            for perm_name, perm in perms_to_test:
                for crib_mode, crib_pairs, pt_positions in crib_targets:
                    ct_positions = [perm[pos] for pos in pt_positions]
                    for alpha_name, variant in MODES:
                        rc_enc = rc_by_alpha[alpha_name]
                        c_vals = [rc_enc[pos] for pos in ct_positions]
                        p_vals = crib_pt_by_alpha[alpha_name]
                        for order_name, k_positions in (
                            ("sub_then_trans", pt_positions),
                            ("trans_then_sub", ct_positions),
                        ):
                            for period in range(1, max_period_trans + 1):
                                trans_checks += 1
                                kt = check_periodic_consistency(c_vals, p_vals, k_positions, period, variant)
                                if kt is not None:
                                    stats = evaluate_plaintext_stats(
                                        rc, crib_pairs, kt, alpha_name, variant,
                                        perm_pt_to_ct=perm, cipher_order=order_name,
                                    )
                                    trans_hits.append({
                                        "rules": names[:3],
                                        "removed_count": len(removed),
                                        "reduced_len": L,
                                        "rect": f"{R}x{C}",
                                        "transposition": perm_name,
                                        "crib_mode": crib_mode,
                                        "cipher_order": order_name,
                                        "period": period,
                                        "alphabet": alpha_name,
                                        "variant": variant,
                                        **stats,
                                    })

    return {
        "unique_masks": len(rules),
        "total_rule_names": sum(len(names) for _, names in rules),
        "sub_checks": sub_checks,
        "trans_rule_count": trans_rule_count,
        "trans_checks": trans_checks,
        "sub_hits": sub_hits,
        "trans_hits": trans_hits,
    }


def synthetic_test_part_a() -> dict[str, Any]:
    """Planted synthetic positive test for Part A (both pure periodic sub and route+sub)."""
    rng = random.Random(101)
    # Build English-like plaintext of length 92 (to be padded with 5 'J' nulls -> 97)
    eng_pool = (
        "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGSANDTHEBERLINWALLFELLINNOVEMBER"
        "NINETEENEIGHTYNINEATMIDNIGHTUNDERTHERAINYSOUNDSOFCLOCKS"
    )
    pt92 = list(eng_pool[:92])
    # Place nulls at positions [2, 10, 40, 55, 85] -> n1=2, n2=2, n3=1
    null_positions = [2, 10, 40, 55, 85]
    n1, n2 = 2, 2
    c1_pos = CRIB1_START - n1  # 19
    c2_pos = CRIB2_START - n1 - n2  # 59
    pt92[c1_pos:c1_pos + 13] = list(CRIB1_TEXT)
    pt92[c2_pos:c2_pos + 11] = list(CRIB2_TEXT)
    pt92_str = "".join(pt92)

    # Test A1: Pure periodic Vigenere (KRYPTOS, key="PALIMPSEST", p=10) + 5 nulls of an unused char
    ct92_init = vigenere_encrypt(pt92_str, "PALIMPSEST", KRYPTOS_ALPHABET)
    crib_ct_chars = set(ct92_init[c1_pos:c1_pos + 13]) | set(ct92_init[c2_pos:c2_pos + 11])
    null_ch = next(ch for ch in STD_ALPHABET if ch not in crib_ct_chars)
    pt92_adj = list(pt92_str)
    for idx in range(92):
        if (c1_pos <= idx < c1_pos + 13) or (c2_pos <= idx < c2_pos + 11):
            continue
        if vigenere_encrypt(pt92_adj[idx], "PALIMPSEST"[idx % 10], KRYPTOS_ALPHABET) == null_ch:
            pt92_adj[idx] = "E" if pt92_adj[idx] != "E" else "T"
    pt92_str = "".join(pt92_adj)
    ct92 = vigenere_encrypt(pt92_str, "PALIMPSEST", KRYPTOS_ALPHABET)
    assert null_ch not in ct92

    # Insert 5 `null_ch` nulls at null_positions
    ct97_list: list[str] = []
    src = 0
    null_set = set(null_positions)
    for i in range(97):
        if i in null_set:
            ct97_list.append(null_ch)
        else:
            ct97_list.append(ct92[src])
            src += 1
    ct97_a1 = "".join(ct97_list)
    res_a1 = run_part_a_on_ct(ct97_a1, run_transpositions=False)
    found_a1 = [
        h for h in res_a1["sub_hits"]
        if h["period"] == 10 and h["alphabet"] == "KRY" and h["variant"] == "vigenere"
        and h["key"] == "PALIMPSEST" and h["non_crib_ioc"] > 0.055
    ]
    assert len(found_a1) >= 1, f"Part A1 synthetic positive FAILED! hits={res_a1['sub_hits']}"

    # Test A2: 4x23 col_major route transposition + periodic Vigenere (STD, key="BERLIN", p=6)
    # Use prefix trim_start_5 (nulls at 0..4) so n1=5, n2=0, n3=0
    pt92_b = list(eng_pool[:92])
    pt92_b[21 - 5:21 - 5 + 13] = list(CRIB1_TEXT)
    pt92_b[63 - 5:63 - 5 + 11] = list(CRIB2_TEXT)
    sub92 = vigenere_encrypt("".join(pt92_b), "BERLIN", STD_ALPHABET)
    # Apply 4x23 col_major transposition (perm[pt_pos] = ct_pos)
    perm = columnar_perm(4, 23, tuple(range(23)), "write_rows_read_cols")
    trans92 = [""] * 92
    for pt_p, ct_p in enumerate(perm):
        trans92[ct_p] = sub92[pt_p]
    ct97_a2 = "XXXXX" + "".join(trans92)
    res_a2 = run_part_a_on_ct(ct97_a2, run_transpositions=True, max_period_sub=12, max_period_trans=8)
    found_a2 = [
        h for h in res_a2["trans_hits"]
        if h["period"] == 6 and h["alphabet"] == "STD" and h["variant"] == "vigenere"
        and h["key"] == "BERLIN" and h["rect"] == "4x23" and h["non_crib_ioc"] > 0.055
    ]
    assert len(found_a2) >= 1, f"Part A2 synthetic positive FAILED!"

    return {
        "a1_passed": True,
        "a1_recovered_key": found_a1[0]["key"],
        "a1_non_crib_ioc": found_a1[0]["non_crib_ioc"],
        "a2_passed": True,
        "a2_recovered_key": found_a2[0]["key"],
        "a2_transposition": found_a2[0]["transposition"],
        "a2_non_crib_ioc": found_a2[0]["non_crib_ioc"],
    }


# =============================================================================
# PART B: Arbitrary Non-Crib Null Scattering x Periodic Substitution (p=1..26)
# =============================================================================

def precompute_reachable_phases(max_p: int = 26, max_nulls: int = 15) -> dict[int, dict[tuple[int, int], tuple[int, int]]]:
    """For each period p, map reachable (phi1, phi2) -> example (n1, n2) with n1+n2 <= max_nulls."""
    reachable: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}
    for p in range(1, max_p + 1):
        mp: dict[tuple[int, int], tuple[int, int]] = {}
        for n1 in range(0, min(max_nulls, CRIB1_START) + 1):
            phi1 = (CRIB1_START - n1) % p
            for n2 in range(0, max_nulls - n1 + 1):
                phi2 = (CRIB2_START - n1 - n2) % p
                if (phi1, phi2) not in mp:
                    mp[(phi1, phi2)] = (n1, n2)
        reachable[p] = mp
    return reachable


def analyze_part_b_single(
    c1_ct: str,
    c2_ct: str,
    reachable_map: dict[int, dict[tuple[int, int], tuple[int, int]]],
    max_p: int = 26,
    collect_details: bool = False,
) -> dict[str, Any]:
    """Exhaustively enumerate all p=1..max_p x (phi1, phi2) x 6 modes for 24/24 consistency."""
    len1 = len(CRIB1_TEXT)  # 13
    len2 = len(CRIB2_TEXT)  # 11

    consistent_delta_by_p: dict[int, int] = {p: 0 for p in range(1, max_p + 1)}
    consistent_pairs_by_p: dict[int, int] = {p: 0 for p in range(1, max_p + 1)}
    reachable_pairs_by_p: dict[int, int] = {p: 0 for p in range(1, max_p + 1)}
    overlap_ge_counts: dict[int, int] = {k: 0 for k in range(1, 12)}  # counts of (p, mode, delta)
    reachable_overlap_ge_counts: dict[int, int] = {k: 0 for k in range(1, 12)}
    max_overlap_consistent = 0
    max_forced_c1_from_c2 = 0
    max_forced_c1_reachable = 0
    min_consistent_period: int | None = None
    min_consistent_period_reachable: int | None = None
    detailed_solutions: list[dict[str, Any]] = []

    for alpha_name, variant in MODES:
        idx = ALPHA_IDX[alpha_name]
        k1 = [key_val_from_cp(idx[c], idx[p], variant) for c, p in zip(c1_ct, CRIB1_TEXT)]
        k2 = [key_val_from_cp(idx[c], idx[p], variant) for c, p in zip(c2_ct, CRIB2_TEXT)]

        for p in range(1, max_p + 1):
            # Internal consistency of Crib 1
            map1: dict[int, int] = {}
            ok1 = True
            for i, kv in enumerate(k1):
                r = i % p
                prev = map1.get(r)
                if prev is None:
                    map1[r] = kv
                elif prev != kv:
                    ok1 = False
                    break
            if not ok1:
                continue

            # Internal consistency of Crib 2
            map2: dict[int, int] = {}
            ok2 = True
            for j, kv in enumerate(k2):
                r = j % p
                prev = map2.get(r)
                if prev is None:
                    map2[r] = kv
                elif prev != kv:
                    ok2 = False
                    break
            if not ok2:
                continue

            # Check all relative phases delta = (phi2 - phi1) % p
            reach_p = reachable_map[p]
            for delta in range(p):
                ok = True
                overlap_res = 0
                for r2, kv2 in map2.items():
                    r1 = (r2 + delta) % p
                    kv1 = map1.get(r1)
                    if kv1 is not None:
                        if kv1 != kv2:
                            ok = False
                            break
                        overlap_res += 1
                if not ok:
                    continue

                # Consistent! Every phi1 in 0..p-1 with phi2 = (phi1 + delta) % p is consistent.
                consistent_delta_by_p[p] += 1
                consistent_pairs_by_p[p] += p
                if min_consistent_period is None or p < min_consistent_period:
                    min_consistent_period = p

                # Forced predictions from BERLINCLOCK (Crib 2) -> EASTNORTHEAST (Crib 1)
                c2_res_shifted = {(r2 + delta) % p for r2 in map2}
                forced_c1 = sum(1 for i in range(len1) if (i % p) in c2_res_shifted)
                forced_c2 = sum(1 for j in range(len2) if ((j + delta) % p) in map1)

                if overlap_res > max_overlap_consistent:
                    max_overlap_consistent = overlap_res
                if forced_c1 > max_forced_c1_from_c2:
                    max_forced_c1_from_c2 = forced_c1
                for thr in range(1, 12):
                    if overlap_res >= thr:
                        overlap_ge_counts[thr] += 1

                # Count reachable (phi1, phi2) pairs for this delta
                reach_examples: list[dict[str, int]] = []
                reach_cnt = 0
                for phi1 in range(p):
                    phi2 = (phi1 + delta) % p
                    ex = reach_p.get((phi1, phi2))
                    if ex is not None:
                        reach_cnt += 1
                        if collect_details and len(reach_examples) < 3:
                            reach_examples.append({"phi1": phi1, "phi2": phi2, "n1": ex[0], "n2": ex[1]})

                if reach_cnt > 0:
                    reachable_pairs_by_p[p] += reach_cnt
                    if min_consistent_period_reachable is None or p < min_consistent_period_reachable:
                        min_consistent_period_reachable = p
                    if forced_c1 > max_forced_c1_reachable:
                        max_forced_c1_reachable = forced_c1
                    for thr in range(1, 12):
                        if overlap_res >= thr:
                            reachable_overlap_ge_counts[thr] += 1

                if collect_details:
                    detailed_solutions.append({
                        "period": p,
                        "alphabet": alpha_name,
                        "variant": variant,
                        "delta": delta,
                        "overlap_residues": overlap_res,
                        "forced_c1_from_c2": forced_c1,
                        "forced_c2_from_c1": forced_c2,
                        "reachable_phase_count": reach_cnt,
                        "reachable_examples": reach_examples,
                    })

    return {
        "min_consistent_period": min_consistent_period,
        "min_consistent_period_reachable": min_consistent_period_reachable,
        "max_overlap_consistent": max_overlap_consistent,
        "max_forced_c1_from_c2": max_forced_c1_from_c2,
        "max_forced_c1_reachable": max_forced_c1_reachable,
        "consistent_delta_by_p": consistent_delta_by_p,
        "consistent_pairs_by_p": consistent_pairs_by_p,
        "reachable_pairs_by_p": reachable_pairs_by_p,
        "overlap_ge_counts": overlap_ge_counts,
        "reachable_overlap_ge_counts": reachable_overlap_ge_counts,
        "detailed_solutions": detailed_solutions,
    }


def synthetic_test_part_b(reachable_map: dict[int, dict[tuple[int, int], tuple[int, int]]]) -> dict[str, Any]:
    """Planted synthetic positive test for Part B (arbitrary scattered nulls, p=8, KRY Beaufort)."""
    rng = random.Random(202)
    # True length = 87 (10 nulls: n1=3, n2=5, n3=2)
    pt87 = [rng.choice(STD_ALPHABET) for _ in range(87)]
    c1_pos = CRIB1_START - 3  # 18
    c2_pos = CRIB2_START - 8  # 55
    pt87[c1_pos:c1_pos + 13] = list(CRIB1_TEXT)
    pt87[c2_pos:c2_pos + 11] = list(CRIB2_TEXT)
    # Encrypt with KRY Beaufort, key="KRYPTOSB" (p=8)
    ct87 = beaufort_decrypt("".join(pt87), "KRYPTOSB", KRYPTOS_ALPHABET)
    # Scatter 3 nulls in 0..20, 5 nulls in 34..62, 2 nulls in 74..96
    null_pos = sorted([1, 7, 15, 36, 41, 48, 53, 60, 77, 91])
    null_set = set(null_pos)
    ct97: list[str] = []
    src = 0
    for i in range(97):
        if i in null_set:
            ct97.append(rng.choice(STD_ALPHABET))
        else:
            ct97.append(ct87[src])
            src += 1
    ct97_str = "".join(ct97)
    res = analyze_part_b_single(
        ct97_str[21:34], ct97_str[63:74], reachable_map, max_p=26, collect_details=True
    )
    expected_delta = ((55 % 8) - (18 % 8)) % 8  # (7 - 2) % 8 = 5
    found = [
        s for s in res["detailed_solutions"]
        if s["period"] == 8 and s["alphabet"] == "KRY" and s["variant"] == "beaufort"
        and s["delta"] == expected_delta and s["reachable_phase_count"] > 0
    ]
    assert len(found) == 1, f"Part B synthetic positive FAILED! found={found}"
    assert found[0]["forced_c1_from_c2"] == 13, "At p=8, len 11 Crib2 covers all 8 residues -> 13/13 forced!"
    return {
        "passed": True,
        "recovered_period": found[0]["period"],
        "recovered_delta": found[0]["delta"],
        "overlap_residues": found[0]["overlap_residues"],
        "forced_c1_from_c2": found[0]["forced_c1_from_c2"],
    }


def run_part_b(n_controls: int = 200) -> dict[str, Any]:
    reachable_map = precompute_reachable_phases(max_p=26, max_nulls=15)
    synth = synthetic_test_part_b(reachable_map)

    # Run on K4
    k4_res = analyze_part_b_single(
        K4_CIPHERTEXT[21:34], K4_CIPHERTEXT[63:74], reachable_map, max_p=26, collect_details=True
    )

    # 200 Shuffled negative controls (shuffle full 97-char K4 ciphertext)
    rng = random.Random(20261206)
    ctrl_min_p: list[int] = []
    ctrl_max_overlap: list[int] = []
    ctrl_max_forced_c1: list[int] = []
    ctrl_max_forced_c1_reach: list[int] = []
    ctrl_delta_by_p: dict[int, list[int]] = {p: [] for p in range(1, 27)}
    ctrl_overlap_ge: dict[int, list[int]] = {k: [] for k in range(1, 12)}
    ctrl_reach_overlap_ge: dict[int, list[int]] = {k: [] for k in range(1, 12)}

    chars = list(K4_CIPHERTEXT)
    for _ in range(n_controls):
        rng.shuffle(chars)
        s = "".join(chars)
        r = analyze_part_b_single(s[21:34], s[63:74], reachable_map, max_p=26, collect_details=False)
        ctrl_min_p.append(r["min_consistent_period"] or 99)
        ctrl_max_overlap.append(r["max_overlap_consistent"])
        ctrl_max_forced_c1.append(r["max_forced_c1_from_c2"])
        ctrl_max_forced_c1_reach.append(r["max_forced_c1_reachable"])
        for p in range(1, 27):
            ctrl_delta_by_p[p].append(r["consistent_delta_by_p"][p])
        for k in range(1, 12):
            ctrl_overlap_ge[k].append(r["overlap_ge_counts"][k])
            ctrl_reach_overlap_ge[k].append(r["reachable_overlap_ge_counts"][k])

    # Summary comparison by period p
    by_period_summary: list[dict[str, Any]] = []
    for p in range(1, 27):
        k4_cnt = k4_res["consistent_delta_by_p"][p]
        c_vals = ctrl_delta_by_p[p]
        mean_c = sum(c_vals) / n_controls
        ge_frac = sum(1 for v in c_vals if v >= k4_cnt) / n_controls if k4_cnt > 0 else 1.0
        any_frac = sum(1 for v in c_vals if v > 0) / n_controls
        by_period_summary.append({
            "period": p,
            "k4_consistent_deltas": k4_cnt,
            "k4_reachable_pairs": k4_res["reachable_pairs_by_p"][p],
            "ctrl_mean_deltas": round(mean_c, 3),
            "ctrl_max_deltas": max(c_vals),
            "ctrl_frac_any_hit": round(any_frac, 4),
            "empirical_p_ge_k4": round(ge_frac, 4),
        })

    # Summary comparison by overlap threshold
    by_overlap_summary: list[dict[str, Any]] = []
    for k in range(1, 7):
        k4_cnt = k4_res["overlap_ge_counts"][k]
        k4_rcnt = k4_res["reachable_overlap_ge_counts"][k]
        c_vals = ctrl_overlap_ge[k]
        rc_vals = ctrl_reach_overlap_ge[k]
        by_overlap_summary.append({
            "min_overlap_residues": k,
            "k4_count": k4_cnt,
            "ctrl_mean": round(sum(c_vals) / n_controls, 3),
            "ctrl_frac_ge_k4": round(sum(1 for v in c_vals if v >= k4_cnt) / n_controls, 4),
            "k4_reachable_count": k4_rcnt,
            "ctrl_reachable_mean": round(sum(rc_vals) / n_controls, 3),
            "ctrl_reachable_frac_ge_k4": round(sum(1 for v in rc_vals if v >= k4_rcnt) / n_controls, 4),
        })

    # Top K4 solutions with highest overlap
    top_overlap_solutions = sorted(
        [s for s in k4_res["detailed_solutions"] if s["overlap_residues"] >= 1],
        key=lambda s: (-s["overlap_residues"], s["period"], -s["reachable_phase_count"]),
    )[:30]

    return {
        "synthetic_test": synth,
        "n_controls": n_controls,
        "total_phase_mode_checks_k4": sum(p * p * len(MODES) for p in range(1, 27)),
        "k4_min_consistent_period": k4_res["min_consistent_period"],
        "k4_min_consistent_period_reachable": k4_res["min_consistent_period_reachable"],
        "k4_max_overlap_consistent": k4_res["max_overlap_consistent"],
        "k4_max_forced_c1_from_c2": k4_res["max_forced_c1_from_c2"],
        "k4_max_forced_c1_reachable": k4_res["max_forced_c1_reachable"],
        "ctrl_min_period_le_k4_frac": round(
            sum(1 for v in ctrl_min_p if v <= (k4_res["min_consistent_period"] or 99)) / n_controls, 4
        ),
        "ctrl_max_overlap_ge_k4_frac": round(
            sum(1 for v in ctrl_max_overlap if v >= k4_res["max_overlap_consistent"]) / n_controls, 4
        ),
        "ctrl_max_forced_c1_ge_k4_frac": round(
            sum(1 for v in ctrl_max_forced_c1 if v >= k4_res["max_forced_c1_from_c2"]) / n_controls, 4
        ),
        "ctrl_max_forced_c1_reach_ge_k4_frac": round(
            sum(1 for v in ctrl_max_forced_c1_reach if v >= k4_res["max_forced_c1_reachable"]) / n_controls, 4
        ),
        "by_period_summary": by_period_summary,
        "by_overlap_summary": by_overlap_summary,
        "top_overlap_solutions": top_overlap_solutions,
    }


# =============================================================================
# PART C: 1..3-char Nulls / Target Lengths (96, 95, 94, 92, 91, 90) + Columnar
# =============================================================================

def fast_columnar_scan_case(
    rc: str,
    shifted_cribs: list[tuple[int, str]],
    width: int,
    col_orders: list[tuple[int, ...]],
    periods: range,
) -> tuple[int, list[dict[str, Any]]]:
    """Fast exact scan of all col_orders x 2 directions x 2 cipher orders x 6 modes x periods."""
    L = len(rc)
    assert L % width == 0
    R = L // width

    rc_std = encode_text(rc, "STD")
    rc_kry = encode_text(rc, "KRY")
    rc_by_alpha = {"STD": rc_std, "KRY": rc_kry}

    pt_pos = [pos for pos, _ in shifted_cribs]
    pt_r = [pos // width for pos in pt_pos]
    pt_c = [pos % width for pos in pt_pos]
    # For write_cols_read_rows (inverse): pt_pos = rank[c] * R + r -> ct_pos = r * width + c
    # Let's precompute pt_col_slot = pt_pos // R, pt_row_in_col = pt_pos % R
    pt_col_slot = [pos // R for pos in pt_pos]
    pt_row_in_col = [pos % R for pos in pt_pos]

    pt_vals_by_alpha = {
        "STD": [ALPHA_IDX["STD"][ch] for _, ch in shifted_cribs],
        "KRY": [ALPHA_IDX["KRY"][ch] for _, ch in shifted_cribs],
    }

    # Precompute residue-matched pairs (j1, j2) for Sub->Trans for each period
    # (Early exit on first mismatching pair makes Sub->Trans ~20x faster!)
    sub_first_pairs: dict[int, list[tuple[int, int]]] = {}
    for p in periods:
        first_seen: dict[int, int] = {}
        pairs: list[tuple[int, int]] = []
        for j, pos in enumerate(pt_pos):
            res = pos % p
            if res in first_seen:
                pairs.append((first_seen[res], j))
            else:
                first_seen[res] = j
        sub_first_pairs[p] = pairs

    # Precompute expected PT differences for each (alpha, variant, period)
    # Vig: (c1 - p1) == (c2 - p2) <=> (c1 - c2) % 26 == (p1 - p2) % 26
    # Beau: (c1 + p1) == (c2 + p2) <=> (c1 - c2) % 26 == (p2 - p1) % 26
    # Var: (p1 - c1) == (p2 - c2) <=> (c1 - c2) % 26 == (p1 - p2) % 26
    # Notice Vig and Var have IDENTICAL consistency! (Just negated key!)
    # Checking Vig/Var once and Beau once cuts Sub->Trans checks in half!
    pt_diff_vig: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    pt_diff_beau: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for alpha_name in ("STD", "KRY"):
        pv = pt_vals_by_alpha[alpha_name]
        for p in periods:
            pairs = sub_first_pairs[p]
            pt_diff_vig[(alpha_name, p)] = [(j1, j2, (pv[j1] - pv[j2]) % 26) for j1, j2 in pairs]
            pt_diff_beau[(alpha_name, p)] = [(j1, j2, (pv[j2] - pv[j1]) % 26) for j1, j2 in pairs]

    hits: list[dict[str, Any]] = []
    checks = 0
    n_periods = len(periods)
    rank = [0] * width

    for co in col_orders:
        for idx_c, col in enumerate(co):
            rank[col] = idx_c

        # Direction 1: write_rows_read_cols -> ct_pos[j] = rank[pt_c[j]] * R + pt_r[j]
        ct_pos_rw = [rank[pt_c[j]] * R + pt_r[j] for j in range(24)]
        # Direction 2: write_cols_read_rows -> ct_pos[j] = pt_row_in_col[j] * width + co[pt_col_slot[j]]
        ct_pos_cw = [pt_row_in_col[j] * width + co[pt_col_slot[j]] for j in range(24)]

        for direction, ct_pos in (("write_rows_read_cols", ct_pos_rw), ("write_cols_read_rows", ct_pos_cw)):
            for alpha_name in ("STD", "KRY"):
                rc_enc = rc_by_alpha[alpha_name]
                cv = [rc_enc[pos] for pos in ct_pos]
                pv = pt_vals_by_alpha[alpha_name]

                # --- Order 1: sub_then_trans ---
                checks += n_periods * 3  # 3 variants
                for p in periods:
                    # Vig & Var
                    ok_vv = True
                    for j1, j2, diff in pt_diff_vig[(alpha_name, p)]:
                        if (cv[j1] - cv[j2]) % 26 != diff:
                            ok_vv = False
                            break
                    if ok_vv:
                        perm = columnar_perm(R, width, co, direction)
                        for variant in ("vigenere", "variant"):
                            kt = check_periodic_consistency(cv, pv, pt_pos, p, variant)
                            assert kt is not None
                            stats = evaluate_plaintext_stats(
                                rc, shifted_cribs, kt, alpha_name, variant,
                                perm_pt_to_ct=perm, cipher_order="sub_then_trans",
                            )
                            hits.append({
                                "width": width,
                                "rect": f"{R}x{width}",
                                "col_order": list(co),
                                "direction": direction,
                                "cipher_order": "sub_then_trans",
                                "period": p,
                                "alphabet": alpha_name,
                                "variant": variant,
                                **stats,
                            })
                    # Beaufort
                    ok_b = True
                    for j1, j2, diff in pt_diff_beau[(alpha_name, p)]:
                        if (cv[j1] - cv[j2]) % 26 != diff:
                            ok_b = False
                            break
                    if ok_b:
                        perm = columnar_perm(R, width, co, direction)
                        kt = check_periodic_consistency(cv, pv, pt_pos, p, "beaufort")
                        assert kt is not None
                        stats = evaluate_plaintext_stats(
                            rc, shifted_cribs, kt, alpha_name, "beaufort",
                            perm_pt_to_ct=perm, cipher_order="sub_then_trans",
                        )
                        hits.append({
                            "width": width,
                            "rect": f"{R}x{width}",
                            "col_order": list(co),
                            "direction": direction,
                            "cipher_order": "sub_then_trans",
                            "period": p,
                            "alphabet": alpha_name,
                            "variant": "beaufort",
                            **stats,
                        })

                # --- Order 2: trans_then_sub ---
                checks += n_periods * 3
                k_vig = [(cv[j] - pv[j]) % 26 for j in range(24)]
                k_beau = [(cv[j] + pv[j]) % 26 for j in range(24)]
                for p in periods:
                    # Vig & Var (identical consistency)
                    seen_v = [-1] * p
                    ok_vv = True
                    for j in range(24):
                        r = ct_pos[j] % p
                        kv = k_vig[j]
                        sv = seen_v[r]
                        if sv == -1:
                            seen_v[r] = kv
                        elif sv != kv:
                            ok_vv = False
                            break
                    if ok_vv:
                        perm = columnar_perm(R, width, co, direction)
                        for variant in ("vigenere", "variant"):
                            kt = check_periodic_consistency(cv, pv, ct_pos, p, variant)
                            assert kt is not None
                            stats = evaluate_plaintext_stats(
                                rc, shifted_cribs, kt, alpha_name, variant,
                                perm_pt_to_ct=perm, cipher_order="trans_then_sub",
                            )
                            hits.append({
                                "width": width,
                                "rect": f"{R}x{width}",
                                "col_order": list(co),
                                "direction": direction,
                                "cipher_order": "trans_then_sub",
                                "period": p,
                                "alphabet": alpha_name,
                                "variant": variant,
                                **stats,
                            })
                    # Beaufort
                    seen_b = [-1] * p
                    ok_b = True
                    for j in range(24):
                        r = ct_pos[j] % p
                        kv = k_beau[j]
                        sv = seen_b[r]
                        if sv == -1:
                            seen_b[r] = kv
                        elif sv != kv:
                            ok_b = False
                            break
                    if ok_b:
                        perm = columnar_perm(R, width, co, direction)
                        kt = check_periodic_consistency(cv, pv, ct_pos, p, "beaufort")
                        assert kt is not None
                        stats = evaluate_plaintext_stats(
                            rc, shifted_cribs, kt, alpha_name, "beaufort",
                            perm_pt_to_ct=perm, cipher_order="trans_then_sub",
                        )
                        hits.append({
                            "width": width,
                            "rect": f"{R}x{width}",
                            "col_order": list(co),
                            "direction": direction,
                            "cipher_order": "trans_then_sub",
                            "period": p,
                            "alphabet": alpha_name,
                            "variant": "beaufort",
                            **stats,
                        })

    return checks, hits


def synthetic_test_part_c() -> dict[str, Any]:
    """Planted synthetic positive tests for Part C (both Sub->Trans 5x19 and Trans->Sub 4x24)."""
    eng = (
        "INTHEYEARNINETEENEIGHTYNINETHEBERLINWALLCAMECRASHINGDOWNANDPEOPLECELEBRATED"
        "ACROSSEUROPEWITHGREATHOPEANDJOYFORTHEFUTURE"
    )
    # Test C1: len=95 (5x19), Sub(STD Vig, key="BERLIN", p=6) -> Trans(w=5, col_order=(2,0,4,1,3))
    # + 2 nulls at [4, 44]
    pt95 = list(eng[:95])
    pt95[21 - 1:21 - 1 + 13] = list(CRIB1_TEXT)
    pt95[63 - 2:63 - 2 + 11] = list(CRIB2_TEXT)
    sub95 = vigenere_encrypt("".join(pt95), "BERLIN", STD_ALPHABET)
    co1 = (2, 0, 4, 1, 3)
    perm1 = columnar_perm(19, 5, co1, "write_rows_read_cols")
    ct95 = [""] * 95
    for p_i, c_i in enumerate(perm1):
        ct95[c_i] = sub95[p_i]
    rc1 = "".join(ct95)
    # Build shifted_cribs for n1=1, n2=1
    shifted1 = [(20 + i, CRIB1_TEXT[i]) for i in range(13)] + [(61 + j, CRIB2_TEXT[j]) for j in range(11)]
    _, hits1 = fast_columnar_scan_case(rc1, shifted1, 5, get_col_orders(5, 7), range(2, 13))
    found1 = [
        h for h in hits1
        if h["period"] == 6 and h["alphabet"] == "STD" and h["variant"] == "vigenere"
        and h["col_order"] == list(co1) and h["cipher_order"] == "sub_then_trans"
        and h["key"] == "BERLIN" and h["non_crib_ioc"] > 0.055
    ]
    assert len(found1) >= 1, f"Part C1 synthetic positive FAILED! hits={hits1}"

    # Test C2: len=96 (4x24), Trans(w=4, col_order=(3,1,0,2), write_cols_read_rows) -> Sub(KRY Beau, key="KRYPTOS", p=7)
    # + 1 null at pos 10 (n1=1, n2=0)
    pt96 = list(eng[:96])
    pt96[21 - 1:21 - 1 + 13] = list(CRIB1_TEXT)
    pt96[63 - 1:63 - 1 + 11] = list(CRIB2_TEXT)
    co2 = (3, 1, 0, 2)
    perm2 = columnar_perm(24, 4, co2, "write_cols_read_rows")
    inter96 = [""] * 96
    for p_i, c_i in enumerate(perm2):
        inter96[c_i] = pt96[p_i]
    rc2 = beaufort_decrypt("".join(inter96), "KRYPTOS", KRYPTOS_ALPHABET)
    shifted2 = [(20 + i, CRIB1_TEXT[i]) for i in range(13)] + [(62 + j, CRIB2_TEXT[j]) for j in range(11)]
    _, hits2 = fast_columnar_scan_case(rc2, shifted2, 4, get_col_orders(4, 7), range(2, 13))
    found2 = [
        h for h in hits2
        if h["period"] == 7 and h["alphabet"] == "KRY" and h["variant"] == "beaufort"
        and h["col_order"] == list(co2) and h["direction"] == "write_cols_read_rows"
        and h["cipher_order"] == "trans_then_sub" and h["key"] == "KRYPTOS"
        and h["non_crib_ioc"] > 0.055
    ]
    assert len(found2) >= 1, f"Part C2 synthetic positive FAILED! hits={hits2}"

    return {
        "c1_passed": True,
        "c1_key": found1[0]["key"],
        "c1_col_order": found1[0]["col_order"],
        "c1_non_crib_ioc": found1[0]["non_crib_ioc"],
        "c2_passed": True,
        "c2_key": found2[0]["key"],
        "c2_col_order": found2[0]["col_order"],
        "c2_non_crib_ioc": found2[0]["non_crib_ioc"],
    }


def build_part_c_cases(ct: str) -> list[tuple[str, frozenset[int], list[int]]]:
    """Build (case_name, removed_mask, widths) for target lengths 96, 95, 94, 92, 91, 90."""
    crib_ct_letters = {ct[i] for i in CRIB_POS_SET}
    disjoint = sorted(set(STD_ALPHABET) - crib_ct_letters)
    pos_all = {ch: {i for i, c in enumerate(ct) if c == ch} for ch in STD_ALPHABET}
    pos_nc = {ch: {i for i, c in enumerate(ct) if c == ch and i not in CRIB_POS_SET} for ch in STD_ALPHABET}

    cases: list[tuple[str, frozenset[int], list[int]]] = []
    seen: set[frozenset[int]] = set()

    def add_case(name: str, mask: set[int], widths: list[int]) -> None:
        fm = frozenset(mask)
        if not fm or not fm.isdisjoint(CRIB_POS_SET) or fm in seen:
            return
        seen.add(fm)
        cases.append((name, fm, widths))

    # Length 96 (1 null removed): ALL 73 single non-crib positions (includes noncrib_N!)
    # Widths: 3 (3x32), 4 (4x24), 6 (6x16), 8 (8x12)
    for pos in range(97):
        if pos not in CRIB_POS_SET:
            label = f"len96_pos{pos}_{ct[pos]}"
            add_case(label, {pos}, [3, 4, 6, 8])

    # Length 95 (2 nulls removed): count-2 letters (C, E, H, X disjoint + F, Q, R non-crib)
    # Width: 5 (5x19)
    for ch in STD_ALPHABET:
        if len(pos_nc[ch]) == 2:
            prefix = "whole" if ch in disjoint else "noncrib"
            add_case(f"len95_{prefix}_{ch}", pos_nc[ch], [5])

    # Length 94 (3 nulls removed): count-3 letters (D, J disjoint + G, L, Z non-crib)
    # Width: 2 (2x47)
    for ch in STD_ALPHABET:
        if len(pos_nc[ch]) == 3:
            prefix = "whole" if ch in disjoint else "noncrib"
            add_case(f"len94_{prefix}_{ch}", pos_nc[ch], [2])

    # Length 92 (5 nulls removed): count-5 disjoint singles (B, O, W) & pairs summing to 5
    # Width: 4 (4x23)
    for ch in disjoint:
        if len(pos_all[ch]) == 5:
            add_case(f"len92_whole_{ch}", pos_all[ch], [4])
    for c1, c2 in combinations(disjoint, 2):
        s = pos_all[c1] | pos_all[c2]
        if len(s) == 5:
            add_case(f"len92_whole_{c1}{c2}", s, [4])

    # Length 91 (6 nulls removed): U (count 6) + K (noncrib count 6) + disjoint pairs/triples summing to 6
    # Width: 7 (7x13, full 7!=5040!)
    for ch in STD_ALPHABET:
        if len(pos_nc[ch]) == 6:
            prefix = "whole" if ch in disjoint else "noncrib"
            add_case(f"len91_{prefix}_{ch}", pos_nc[ch], [7])
    for c1, c2 in combinations(disjoint, 2):
        s = pos_all[c1] | pos_all[c2]
        if len(s) == 6:
            add_case(f"len91_whole_{c1}{c2}", s, [7])
    for c1, c2, c3 in combinations(disjoint, 3):
        s = pos_all[c1] | pos_all[c2] | pos_all[c3]
        if len(s) == 6:
            add_case(f"len91_whole_{c1}{c2}{c3}", s, [7])

    # Length 90 (7 nulls removed): disjoint pairs & triples summing to 7
    # Widths: 2, 3, 5, 6 (exhaustive) and 9, 10 (keyword/rep)
    for c1, c2 in combinations(disjoint, 2):
        s = pos_all[c1] | pos_all[c2]
        if len(s) == 7:
            add_case(f"len90_whole_{c1}{c2}", s, [2, 3, 5, 6, 9, 10])
    for c1, c2, c3 in combinations(disjoint, 3):
        s = pos_all[c1] | pos_all[c2] | pos_all[c3]
        if len(s) == 7:
            add_case(f"len90_whole_{c1}{c2}{c3}", s, [2, 3, 5, 6, 9, 10])

    return cases


def run_part_c(ct: str) -> dict[str, Any]:
    cases = build_part_c_cases(ct)
    col_orders_cache: dict[int, list[tuple[int, ...]]] = {}
    periods = range(2, 13)

    total_checks = 0
    total_perms_tested = 0
    all_hits: list[dict[str, Any]] = []
    by_length_stats: dict[int, dict[str, int]] = {}

    for case_name, mask, widths in cases:
        rc, shifted_cribs, n1, n2, n3 = apply_removal_mask(ct, mask)
        L = len(rc)
        st = by_length_stats.setdefault(L, {"cases": 0, "perms": 0, "checks": 0, "hits": 0})
        st["cases"] += 1
        for w in widths:
            if w not in col_orders_cache:
                col_orders_cache[w] = get_col_orders(w, exhaustive_limit=7)
            orders = col_orders_cache[w]
            checks, hits = fast_columnar_scan_case(rc, shifted_cribs, w, orders, periods)
            total_checks += checks
            total_perms_tested += len(orders) * 2  # 2 directions
            st["perms"] += len(orders) * 2
            st["checks"] += checks
            st["hits"] += len(hits)
            for h in hits:
                h["case"] = case_name
                h["reduced_len"] = L
                h["n1_n2_n3"] = [n1, n2, n3]
                all_hits.append(h)

    return {
        "total_cases": len(cases),
        "total_perms_tested": total_perms_tested,
        "total_checks": total_checks,
        "by_length_stats": {str(k): v for k, v in sorted(by_length_stats.items())},
        "hits": all_hits,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 1: Irregular Nulls / Rule-Based Skipping ===")

    # 1. Synthetic Positive Tests
    print("\n[1/4] Running planted synthetic positive tests...")
    t_syn = time.perf_counter()
    synth_a = synthetic_test_part_a()
    print(f"  Part A synthetic: PASSED (A1 key={synth_a['a1_recovered_key']} IoC={synth_a['a1_non_crib_ioc']}, "
          f"A2 key={synth_a['a2_recovered_key']} IoC={synth_a['a2_non_crib_ioc']})")
    synth_c = synthetic_test_part_c()
    print(f"  Part C synthetic: PASSED (C1 key={synth_c['c1_key']} IoC={synth_c['c1_non_crib_ioc']}, "
          f"C2 key={synth_c['c2_key']} IoC={synth_c['c2_non_crib_ioc']})")
    print(f"  Synthetic A+C done in {time.perf_counter() - t_syn:.2f}s (Part B synthetic runs in Part B)")

    # 2. Part A on K4 + 20 shuffled negative controls (Part A1)
    print("\n[2/4] Running Part A on K4 (deterministic skip rules + periodic sub & divisor-rect transpositions)...")
    t_a = time.perf_counter()
    part_a_k4 = run_part_a_on_ct(K4_CIPHERTEXT, run_transpositions=True)
    # 20 shuffled negative controls for Part A1
    rng_a = random.Random(303)
    ctrl_a_sub_hits = 0
    ctrl_a_max_ioc = 0.0
    chars = list(K4_CIPHERTEXT)
    for _ in range(20):
        rng_a.shuffle(chars)
        r_ctrl = run_part_a_on_ct("".join(chars), run_transpositions=False)
        ctrl_a_sub_hits += len(r_ctrl["sub_hits"])
        for h in r_ctrl["sub_hits"]:
            if h["non_crib_ioc"] > ctrl_a_max_ioc:
                ctrl_a_max_ioc = h["non_crib_ioc"]
    part_a_k4["shuffled_controls_20_sub"] = {
        "total_hits": ctrl_a_sub_hits,
        "mean_hits_per_trial": round(ctrl_a_sub_hits / 20.0, 3),
        "max_non_crib_ioc": ctrl_a_max_ioc,
    }
    part_a_k4["synthetic_test"] = synth_a
    part_a_k4["elapsed_sec"] = round(time.perf_counter() - t_a, 2)
    print(f"  Part A done in {part_a_k4['elapsed_sec']}s: "
          f"unique_masks={part_a_k4['unique_masks']}, "
          f"sub_checks={part_a_k4['sub_checks']}, sub_hits={len(part_a_k4['sub_hits'])}, "
          f"trans_checks={part_a_k4['trans_checks']}, trans_hits={len(part_a_k4['trans_hits'])}, "
          f"ctrl20_sub_mean={part_a_k4['shuffled_controls_20_sub']['mean_hits_per_trial']}")

    # 3. Part B on K4 + 200 shuffled negative controls
    print("\n[3/4] Running Part B on K4 (arbitrary non-crib null scattering p=1..26 + 200 shuffled controls)...")
    t_b = time.perf_counter()
    part_b = run_part_b(n_controls=200)
    part_b["elapsed_sec"] = round(time.perf_counter() - t_b, 2)
    print(f"  Part B synthetic: PASSED (p={part_b['synthetic_test']['recovered_period']}, "
          f"forced_c1={part_b['synthetic_test']['forced_c1_from_c2']}/13)")
    print(f"  Part B done in {part_b['elapsed_sec']}s: "
          f"k4_min_p={part_b['k4_min_consistent_period']} (reachable={part_b['k4_min_consistent_period_reachable']}), "
          f"k4_max_overlap={part_b['k4_max_overlap_consistent']} (ctrl_p={part_b['ctrl_max_overlap_ge_k4_frac']}), "
          f"k4_max_forced_c1={part_b['k4_max_forced_c1_from_c2']} (ctrl_p={part_b['ctrl_max_forced_c1_ge_k4_frac']})")

    # 4. Part C on K4 + 5 shuffled negative controls (on specific-char cases)
    print("\n[4/4] Running Part C on K4 (target lengths 96/95/94/92/91/90 + columnar w=2..10 x p=2..12)...")
    t_c = time.perf_counter()
    part_c_k4 = run_part_c(K4_CIPHERTEXT)
    # Shuffled control (5 trials on specific-char cases for lengths 95, 92, 90 + 5 random single-null len96)
    rng_c = random.Random(404)
    ctrl_c_hits = 0
    ctrl_c_checks = 0
    for _ in range(5):
        rng_c.shuffle(chars)
        s = "".join(chars)
        # Test 5 random single-null len96 cases (w=3,4,6,8) + all len95 count-2 cases (w=5)
        nc_positions = [i for i in range(97) if i not in CRIB_POS_SET]
        for pos in rng_c.sample(nc_positions, 5):
            rc, sc, _, _, _ = apply_removal_mask(s, frozenset({pos}))
            for w in (3, 4, 6, 8):
                ck, ht = fast_columnar_scan_case(rc, sc, w, get_col_orders(w, 7), range(2, 13))
                ctrl_c_checks += ck
                ctrl_c_hits += len(ht)
    part_c_k4["shuffled_control_5"] = {
        "total_checks": ctrl_c_checks,
        "total_hits": ctrl_c_hits,
    }
    part_c_k4["synthetic_test"] = synth_c
    part_c_k4["elapsed_sec"] = round(time.perf_counter() - t_c, 2)
    print(f"  Part C done in {part_c_k4['elapsed_sec']}s: "
          f"cases={part_c_k4['total_cases']}, perms={part_c_k4['total_perms_tested']:,}, "
          f"checks={part_c_k4['total_checks']:,}, hits={len(part_c_k4['hits'])}, "
          f"ctrl_hits={ctrl_c_hits}/{ctrl_c_checks:,}")

    total_elapsed = round(time.perf_counter() - t0, 2)
    results = {
        "experiment": "exp1_null_skip",
        "description": "Irregular nulls / rule-based skipping (breaking 97-char fixed length) on Kryptos K4",
        "total_elapsed_sec": total_elapsed,
        "part_a": part_a_k4,
        "part_b": part_b,
        "part_c": part_c_k4,
    }

    out_path = Path(__file__).resolve().parent / "exp1_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path} (total elapsed: {total_elapsed}s)")


if __name__ == "__main__":
    main()
