"""Experiment H25: Non-Periodic Null Insertion / Crib Distance Shift Delta + Periodic Polyalphabetic Substitution.

Tests whether non-periodic null insertions (in the gap between EASTNORTHEAST and
BERLINCLOCK, before pos 21, or as keystream skips inside the cribs) can rescue
periodic polyalphabetic substitution (Vigenere/Beaufort/Variant Beaufort over
STD/KRYPTOS, Arbitrary Quagmire III, or General Periodic Bijection):

  Part A1: Single-crib internal consistency of EASTNORTHEAST (len 13) alone and
           BERLINCLOCK (len 11) alone across p = 1..26 for all 6 standard modes,
           Arbitrary Quagmire III (fixed-point + bijection + shared-pair merge),
           and General Periodic Bijection.
  Part A2: Gap Null Shift (Delta in -15..+15) x Period (p = 1..26) across all
           6 standard modes + Arbitrary Quagmire III + General Periodic Bijection,
           with exact constraint counts, p-values, and shifted periodic IoC.
  Part B1: Single-skip and double-skip keystream alignments INSIDE each crib
           (1..2 skips in ENE and/or BC; Hold, Jump, and Exclude models) across
           p = 2..14, all 6 standard modes, and all relative phases 0..p-1.
  Part B2: 1..2 null-character deletion scan over K4 measuring periodic IoC
           (p = 2..14) to detect whether removing 1..2 nulls restores English
           coset structure.

Pure cryptanalysis only. All solvers are verified with synthetic roundtrip tests.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
    periodic_ioc,
    vigenere_encrypt,
)

N = len(K4_CIPHERTEXT)
ENE_START = 21
ENE_PT = "EASTNORTHEAST"
ENE_CT = K4_CIPHERTEXT[ENE_START : ENE_START + len(ENE_PT)]

BC_START = 63
BC_PT = "BERLINCLOCK"
BC_CT = K4_CIPHERTEXT[BC_START : BC_START + len(BC_PT)]

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
MODES: tuple[str, ...] = ("vigenere", "beaufort", "variant")
STD_COMBOS: list[tuple[str, str]] = [
    (alpha_name, mode) for alpha_name in ("STD", "KRYPTOS") for mode in MODES
]


def key_val(c_ch: str, p_ch: str, alpha_name: str, mode: str) -> int:
    idx = ALPHA_IDX[alpha_name]
    c_v, p_v = idx[c_ch], idx[p_ch]
    if mode == "vigenere":
        return (c_v - p_v) % 26
    if mode == "beaufort":
        return (c_v + p_v) % 26
    if mode == "variant":
        return (p_v - c_v) % 26
    raise ValueError(f"Unknown mode: {mode}")


def precompute_crib_keys(
    ct: str, pt: str
) -> dict[tuple[str, str], list[int]]:
    return {
        (alpha_name, mode): [
            key_val(c_ch, p_ch, alpha_name, mode)
            for c_ch, p_ch in zip(ct, pt)
        ]
        for alpha_name, mode in STD_COMBOS
    }


ENE_KEYS = precompute_crib_keys(ENE_CT, ENE_PT)
BC_KEYS = precompute_crib_keys(BC_CT, BC_PT)


def score_periodic_keys(
    positions: list[int], keys: list[int], period: int
) -> tuple[int, int, int]:
    """Return (max_matches, total_chars, constraints) for periodic key consistency.

    constraints = total_chars - num_occupied_residues (number of forced key equalities).
    """
    buckets: dict[int, list[int]] = defaultdict(list)
    for pos, k in zip(positions, keys):
        buckets[pos % period].append(k)
    matches = 0
    for vals in buckets.values():
        if len(vals) == 1:
            matches += 1
        else:
            matches += Counter(vals).most_common(1)[0][1]
    total = len(positions)
    constraints = total - len(buckets)
    return matches, total, constraints


def check_general_bijection(
    positions: list[int], ct: str, pt: str, period: int
) -> tuple[bool, int, int]:
    """Check if (P -> C) is a well-defined bijection within each residue class mod period.

    Returns (is_consistent, violation_count, constraints).
    """
    p_to_c: dict[int, dict[str, str]] = defaultdict(dict)
    c_to_p: dict[int, dict[str, str]] = defaultdict(dict)
    violations = 0
    occupied: set[int] = set()
    for pos, c_ch, p_ch in zip(positions, ct, pt):
        r = pos % period
        occupied.add(r)
        if p_ch in p_to_c[r] and p_to_c[r][p_ch] != c_ch:
            violations += 1
        else:
            p_to_c[r][p_ch] = c_ch
        if c_ch in c_to_p[r] and c_to_p[r][c_ch] != p_ch:
            violations += 1
        else:
            c_to_p[r][c_ch] = p_ch
    constraints = len(positions) - len(occupied)
    return (violations == 0), violations, constraints


def check_arbitrary_quagmire3(
    positions: list[int], ct: str, pt: str, period: int
) -> tuple[bool, int, int]:
    """Check necessary conditions for ANY Quagmire III (any of 26! keyed alphabets).

    In Quagmire III, each residue class r applies a power sigma^(s_r) of a single
    26-cycle sigma. Necessary conditions:
      1. Bijection within each residue class (P1==P2 <=> C1==C2).
      2. Fixed-point consistency: P==C iff s_r == 0, so a residue class containing
         ANY fixed point (P==C) cannot contain ANY non-fixed point (P!=C).
      3. Shared-pair merge: if two residue classes r1, r2 share ANY pair (P, C),
         then s_{r1} == s_{r2}, so their merged pairs must also satisfy (1) and (2).
         (Also all fixed-point residue classes share s_r == 0 and merge together.)
    Returns (is_consistent, violation_count, constraints).
    """
    # Union-Find over occupied residue classes
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    pairs_by_r: dict[int, list[tuple[str, str]]] = defaultdict(list)
    pair_owner: dict[tuple[str, str], int] = {}
    fixed_owner: int | None = None

    for pos, c_ch, p_ch in zip(positions, ct, pt):
        r = pos % period
        if r not in parent:
            parent[r] = r
        pairs_by_r[r].append((p_ch, c_ch))
        if p_ch == c_ch:
            if fixed_owner is None:
                fixed_owner = r
            else:
                union(fixed_owner, r)
        else:
            key = (p_ch, c_ch)
            if key in pair_owner:
                union(pair_owner[key], r)
            else:
                pair_owner[key] = r

    # Group all pairs by merged component
    comp_pairs: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for r, plist in pairs_by_r.items():
        comp_pairs[find(r)].extend(plist)

    violations = 0
    for plist in comp_pairs.values():
        has_fixed = any(p == c for p, c in plist)
        has_nonfixed = any(p != c for p, c in plist)
        if has_fixed and has_nonfixed:
            # Every non-fixed pair in a fixed-point class is a violation
            violations += sum(1 for p, c in plist if p != c)
        p_to_c: dict[str, str] = {}
        c_to_p: dict[str, str] = {}
        for p_ch, c_ch in plist:
            if p_ch in p_to_c and p_to_c[p_ch] != c_ch:
                violations += 1
            else:
                p_to_c[p_ch] = c_ch
            if c_ch in c_to_p and c_to_p[c_ch] != p_ch:
                violations += 1
            else:
                c_to_p[c_ch] = p_ch

    constraints = len(positions) - len(pairs_by_r)
    return (violations == 0), violations, constraints


def shifted_outside_gap_ioc(period: int, delta: int) -> float:
    """Average coset IoC of K4 outside the gap (0..33 at i, 63..96 at i + delta)."""
    cosets: list[list[str]] = [[] for _ in range(period)]
    for i in range(0, 34):
        cosets[i % period].append(K4_CIPHERTEXT[i])
    for i in range(63, N):
        cosets[(i + delta) % period].append(K4_CIPHERTEXT[i])
    valid = ["".join(c) for c in cosets if len(c) >= 2]
    if not valid:
        return 0.0
    return sum(index_of_coincidence(c) for c in valid) / len(valid)


# ---------------------------------------------------------------------------
# Synthetic Roundtrip Self-Tests
# ---------------------------------------------------------------------------
def run_self_tests() -> None:
    rng = random.Random(2026)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(94)]
    # Place ENE at 21..33 and BC at 60..70 (so after inserting 3 nulls in gap 34..59, BC lands at 63..73)
    for idx, ch in enumerate(ENE_PT):
        pt_chars[21 + idx] = ch
    for idx, ch in enumerate(BC_PT):
        pt_chars[60 + idx] = ch
    pt = "".join(pt_chars)
    ct_raw = vigenere_encrypt(pt, "KRYPTOS", KRYPTOS_ALPHABET)
    # Insert 3 nulls at positions 40, 45, 50 (in gap between 34 and 60)
    ct_nulls = ct_raw[:40] + "X" + ct_raw[40:45] + "Q" + ct_raw[45:50] + "Z" + ct_raw[50:]
    assert len(ct_nulls) == 97
    ene_c = ct_nulls[21:34]
    bc_c = ct_nulls[63:74]

    # Recover with Delta = -3, p = 7, KRYPTOS vigenere
    pos = list(range(21, 34)) + list(range(63 - 3, 74 - 3))
    keys = [key_val(c, p, "KRYPTOS", "vigenere") for c, p in zip(ene_c + bc_c, ENE_PT + BC_PT)]
    m, tot, cons = score_periodic_keys(pos, keys, 7)
    assert m == 24 and tot == 24 and cons == 17, f"Expected 24/24, got {m}/{tot}"
    ok_q3, _, _ = check_arbitrary_quagmire3(pos, ene_c + bc_c, ENE_PT + BC_PT, 7)
    ok_bij, _, _ = check_general_bijection(pos, ene_c + bc_c, ENE_PT + BC_PT, 7)
    assert ok_q3 and ok_bij, "Quagmire III / Bijection self-test failed"

    # Also verify Delta = 0 fails on the 3-null synthetic ciphertext
    pos0 = list(range(21, 34)) + list(range(63, 74))
    m0, _, _ = score_periodic_keys(pos0, keys, 7)
    assert m0 < 24, "Expected Delta=0 to fail on 3-null synthetic CT"

    # Synthetic single-skip (keystream hold) inside ENE
    # Encrypt ENE with p=5 where index 5 holds the previous key index
    key5 = [ALPHA_IDX["STD"][c] for c in "HELLO"]
    ene_hold_pos = [21 + i - (1 if i >= 5 else 0) for i in range(len(ENE_PT))]
    ene_hold_ct = "".join(
        STD_ALPHABET[(ALPHA_IDX["STD"][p] + key5[t % 5]) % 26]
        for p, t in zip(ENE_PT, ene_hold_pos)
    )
    hold_keys = [key_val(c, p, "STD", "vigenere") for c, p in zip(ene_hold_ct, ENE_PT)]
    mh, toth, _ = score_periodic_keys(ene_hold_pos, hold_keys, 5)
    assert mh == 13 and toth == 13, "Hold-skip self-test failed"


# ---------------------------------------------------------------------------
# Part A1: Single-Crib Internal Consistency (p = 1..26)
# ---------------------------------------------------------------------------
def run_part_a1() -> dict:
    print("=" * 78)
    print("PART A1: SINGLE-CRIB INTERNAL CONSISTENCY (EASTNORTHEAST alone & BERLINCLOCK alone)")
    print("=" * 78)
    print(f"ENE (pos 21..33, len 13): PT={ENE_PT} | CT={ENE_CT}  (fixed pt: pos 32 S->S)")
    print(f"BC  (pos 63..73, len 11): PT={BC_PT}   | CT={BC_CT}    (fixed pt: pos 73 K->K)")
    print()

    ene_pos = list(range(ENE_START, ENE_START + len(ENE_PT)))
    bc_pos = list(range(BC_START, BC_START + len(BC_PT)))

    header = (
        f"{'p':>2} | {'ENE best6':>9} {'ENE Q3':>6} {'ENE Bij':>7} | "
        f"{'BC best6':>8} {'BC Q3':>5} {'BC Bij':>6} | {'Both6?':>6} {'Consistent 6-modes (ENE & BC)'}"
    )
    print(header)
    print("-" * len(header))

    summary = {
        "ene_consistent_6": {},
        "bc_consistent_6": {},
        "both_consistent_6": {},
        "ene_q3": [],
        "bc_q3": [],
        "ene_bij": [],
        "bc_bij": [],
    }

    for p in range(1, 27):
        ene_best = 0
        bc_best = 0
        ene_ok_modes = []
        bc_ok_modes = []
        both_ok_modes = []

        for combo in STD_COMBOS:
            em, etot, _ = score_periodic_keys(ene_pos, ENE_KEYS[combo], p)
            bm, btot, _ = score_periodic_keys(bc_pos, BC_KEYS[combo], p)
            if em > ene_best:
                ene_best = em
            if bm > bc_best:
                bc_best = bm
            if em == etot:
                ene_ok_modes.append(f"{combo[0][0]}/{combo[1][:3]}")
            if bm == btot:
                bc_ok_modes.append(f"{combo[0][0]}/{combo[1][:3]}")
            if em == etot and bm == btot:
                both_ok_modes.append(f"{combo[0][0]}/{combo[1][:3]}")

        ene_q3, _, _ = check_arbitrary_quagmire3(ene_pos, ENE_CT, ENE_PT, p)
        bc_q3, _, _ = check_arbitrary_quagmire3(bc_pos, BC_CT, BC_PT, p)
        ene_bij, _, _ = check_general_bijection(ene_pos, ENE_CT, ENE_PT, p)
        bc_bij, _, _ = check_general_bijection(bc_pos, BC_CT, BC_PT, p)

        summary["ene_consistent_6"][p] = ene_ok_modes
        summary["bc_consistent_6"][p] = bc_ok_modes
        summary["both_consistent_6"][p] = both_ok_modes
        if ene_q3:
            summary["ene_q3"].append(p)
        if bc_q3:
            summary["bc_q3"].append(p)
        if ene_bij:
            summary["ene_bij"].append(p)
        if bc_bij:
            summary["bc_bij"].append(p)

        if p <= 14:
            modes_str = ", ".join(both_ok_modes) if both_ok_modes else "-"
            print(
                f"{p:>2} | {ene_best:>2}/13     {'YES' if ene_q3 else 'no':>6} {'YES' if ene_bij else 'no':>7} | "
                f"{bc_best:>2}/11    {'YES' if bc_q3 else 'no':>5} {'YES' if bc_bij else 'no':>6} | "
                f"{'YES' if both_ok_modes else 'no':>6} {modes_str}"
            )

    print()
    print("Note: For p >= 13, ENE (len 13) has 0 internal constraints; for p >= 11, BC (len 11) has 0 internal constraints.")
    print(f"  ENE alone consistent (p<=12): 6-modes={[p for p in range(1,13) if summary['ene_consistent_6'][p]]}, "
          f"Quagmire3={[p for p in summary['ene_q3'] if p<=12]}, Bijection={[p for p in summary['ene_bij'] if p<=12]}")
    print(f"  BC  alone consistent (p<=10): 6-modes={[p for p in range(1,11) if summary['bc_consistent_6'][p]]}, "
          f"Quagmire3={[p for p in summary['bc_q3'] if p<=10]}, Bijection={[p for p in summary['bc_bij'] if p<=10]}")
    print(f"  BOTH alone consistent (p<=12): 6-modes={[p for p in range(1,13) if summary['both_consistent_6'][p]]}, "
          f"Quagmire3={[p for p in range(1,13) if p in summary['ene_q3'] and p in summary['bc_q3']]}, "
          f"Bijection={[p for p in range(1,13) if p in summary['ene_bij'] and p in summary['bc_bij']]}")
    print()
    return summary


# ---------------------------------------------------------------------------
# Part A2: Gap Null Shift (Delta in -15..+15) x Period (p = 1..26)
# ---------------------------------------------------------------------------
def run_part_a2() -> dict:
    print("=" * 78)
    print("PART A2: GAP NULL SHIFT (Delta in -15..+15) x PERIODIC POLYALPHABETIC (p = 1..26)")
    print("=" * 78)

    ene_pos = list(range(ENE_START, ENE_START + len(ENE_PT)))
    both_ct = ENE_CT + BC_CT
    both_pt = ENE_PT + BC_PT

    tested = 0
    best_by_p_6: dict[int, tuple[int, int, str, str, int, float]] = {}
    full_hits_6: list[tuple[int, int, str, str, int, float]] = []
    q3_hits: list[tuple[int, int, int, float]] = []
    bij_hits: list[tuple[int, int, int, float]] = []

    for p in range(1, 27):
        best_p = (-1, 0, "", "", 0, 0.0)
        for delta in range(-15, 16):
            bc_pos = [BC_START + delta + i for i in range(len(BC_PT))]
            all_pos = ene_pos + bc_pos
            s_ioc = shifted_outside_gap_ioc(p, delta)

            for alpha_name, mode in STD_COMBOS:
                tested += 1
                keys = ENE_KEYS[(alpha_name, mode)] + BC_KEYS[(alpha_name, mode)]
                m, tot, cons = score_periodic_keys(all_pos, keys, p)
                if m > best_p[0] or (m == best_p[0] and cons > best_p[1]):
                    best_p = (m, cons, alpha_name, mode, delta, s_ioc)
                if m == tot and cons > 0:
                    full_hits_6.append((p, delta, alpha_name, mode, cons, s_ioc))

            tested += 2  # Q3 + Bijection
            ok_q3, _, cons_q3 = check_arbitrary_quagmire3(all_pos, both_ct, both_pt, p)
            if ok_q3 and cons_q3 > 0:
                q3_hits.append((p, delta, cons_q3, s_ioc))

            ok_bij, _, cons_bij = check_general_bijection(all_pos, both_ct, both_pt, p)
            if ok_bij and cons_bij > 0:
                bij_hits.append((p, delta, cons_bij, s_ioc))

        best_by_p_6[p] = best_p

    print(f"Total Part A2 evaluations: {tested:,} (26 periods x 31 deltas x 8 cipher families)")
    print()
    print(f"{'p':>2} | {'Best6':>6} {'Cons':>4} {'Delta':>5} {'Mode':>16} {'ShiftedIoC':>10} | {'#24/24(6)':>9} {'#Q3':>4} {'#Bij':>4}")
    print("-" * 78)
    for p in range(1, 27):
        m, cons, a_name, mode, delta, s_ioc = best_by_p_6[p]
        n_full = sum(1 for x in full_hits_6 if x[0] == p)
        n_q3 = sum(1 for x in q3_hits if x[0] == p)
        n_bij = sum(1 for x in bij_hits if x[0] == p)
        print(
            f"{p:>2} | {m:>2}/24  {cons:>4} {delta:>+5} {f'{a_name}/{mode[:4]}':>16} {s_ioc:>10.4f} | "
            f"{n_full:>9} {n_q3:>4} {n_bij:>4}"
        )

    print()
    # Highlight any 24/24 hits for standard 6 modes (with constraints > 0)
    print(f"Standard 6-mode 24/24 hits with constraints >= 1: {len(full_hits_6)}")
    if full_hits_6:
        # Sort by constraints descending, then period ascending
        full_hits_6.sort(key=lambda x: (-x[4], x[0], abs(x[1])))
        for p, delta, a_name, mode, cons, s_ioc in full_hits_6[:15]:
            pval = 26.0 ** (-cons)
            print(
                f"  p={p:>2}, Delta={delta:>+3}, {a_name}/{mode:<8} | cons={cons:>2} "
                f"(p-val={pval:.2e}) | shifted_IoC={s_ioc:.4f}"
            )
    else:
        print("  NONE!")

    # Highlight Arbitrary Quagmire III hits for p <= 16
    q3_low = [x for x in q3_hits if x[0] <= 16]
    print(f"\nArbitrary Quagmire III consistent (p <= 16, constraints >= 1): {len(q3_low)}")
    for p, delta, cons, s_ioc in sorted(q3_low, key=lambda x: (x[0], abs(x[1])))[:15]:
        print(f"  p={p:>2}, Delta={delta:>+3} | cons={cons:>2} | shifted_IoC={s_ioc:.4f}")

    # Highlight General Bijection hits for p <= 12
    bij_low = [x for x in bij_hits if x[0] <= 12]
    print(f"\nGeneral Periodic Bijection consistent (p <= 12, constraints >= 1): {len(bij_low)}")
    for p, delta, cons, s_ioc in sorted(bij_low, key=lambda x: (x[0], abs(x[1])))[:15]:
        print(f"  p={p:>2}, Delta={delta:>+3} | cons={cons:>2} | shifted_IoC={s_ioc:.4f}")

    print()
    return {
        "tested": tested,
        "best_by_p_6": best_by_p_6,
        "full_hits_6": full_hits_6,
        "q3_hits": q3_hits,
        "bij_hits": bij_hits,
    }


# ---------------------------------------------------------------------------
# Part B1: Single-Skip & Double-Skip Keystream Alignment INSIDE Each Crib
# ---------------------------------------------------------------------------
def generate_skip_alignments(length: int, skip_type: str) -> list[tuple[tuple[int, ...], list[int], list[int]]]:
    """Generate (skip_positions, char_indices, keystream_offsets) for 0, 1, or 2 skips.

    skip_type:
      - 'hold': keystream index pauses (step=0) at each skipped position in 1..length-1
      - 'jump': keystream index jumps (+2) at each skipped position in 1..length-1
      - 'exclude': skipped char in 0..length-1 is excluded from keystream; remaining chars step +1
    """
    out: list[tuple[tuple[int, ...], list[int], list[int]]] = []
    if skip_type in ("hold", "jump"):
        step_delta = -1 if skip_type == "hold" else 1
        char_idx = list(range(length))
        for k in (0, 1, 2):
            for skips in combinations(range(1, length), k):
                skip_set = set(skips)
                offsets = [0]
                for i in range(1, length):
                    offsets.append(offsets[-1] + 1 + (step_delta if i in skip_set else 0))
                out.append((skips, char_idx, offsets))
    elif skip_type == "exclude":
        for k in (0, 1, 2):
            for skips in combinations(range(length), k):
                skip_set = set(skips)
                char_idx = [i for i in range(length) if i not in skip_set]
                offsets = list(range(len(char_idx)))
                out.append((skips, char_idx, offsets))
    else:
        raise ValueError(f"Unknown skip_type: {skip_type}")
    return out


def run_part_b1() -> dict:
    print("=" * 78)
    print("PART B1: KEYSTREAM SKIPS INSIDE CRIBS (0..2 skips/crib, p = 2..14, all 6 modes)")
    print("=" * 78)

    tested = 0
    results_by_type: dict[str, dict] = {}

    for skip_type in ("hold", "jump", "exclude"):
        ene_aligns = generate_skip_alignments(len(ENE_PT), skip_type)
        bc_aligns = generate_skip_alignments(len(BC_PT), skip_type)

        type_hits: list[tuple[int, str, str, int, int, int, tuple, tuple, int]] = []
        best_per_p: dict[int, tuple[int, int, int, str, str]] = {}

        for p in range(2, 15):
            # Pre-filter internally consistent ENE and BC alignments per mode,
            # and also compute overall best_match across all combinations.
            best_m = -1
            best_tot = 24
            best_cons = 0
            best_combo = ("", "")

            for alpha_name, mode in STD_COMBOS:
                ekeys_full = ENE_KEYS[(alpha_name, mode)]
                bkeys_full = BC_KEYS[(alpha_name, mode)]

                # Precompute residue->key dicts for internally consistent alignments
                ene_consistent: list[tuple[tuple[int, ...], dict[int, int], int]] = []
                bc_consistent: list[tuple[tuple[int, ...], dict[int, int], int]] = []

                # Also track top-scoring ENE/BC alignments for crib_best if no full hit
                ene_best_single: list[tuple[int, dict[int, Counter[int]], int]] = []
                bc_best_single: list[tuple[int, dict[int, Counter[int]], int]] = []

                max_ene_m = -1
                for skips, cidx, offs in ene_aligns:
                    buckets: dict[int, Counter[int]] = defaultdict(Counter)
                    for ci, off in zip(cidx, offs):
                        buckets[off % p][ekeys_full[ci]] += 1
                    m = sum(cnt.most_common(1)[0][1] for cnt in buckets.values())
                    if m == len(cidx):
                        ene_consistent.append((skips, {r: next(iter(cnt)) for r, cnt in buckets.items()}, len(cidx)))
                    if m > max_ene_m:
                        max_ene_m = m
                        ene_best_single = [(m, buckets, len(cidx))]
                    elif m == max_ene_m and len(ene_best_single) < 10:
                        ene_best_single.append((m, buckets, len(cidx)))

                max_bc_m = -1
                for skips, cidx, offs in bc_aligns:
                    buckets = defaultdict(Counter)
                    for ci, off in zip(cidx, offs):
                        buckets[off % p][bkeys_full[ci]] += 1
                    m = sum(cnt.most_common(1)[0][1] for cnt in buckets.values())
                    if m == len(cidx):
                        bc_consistent.append((skips, {r: next(iter(cnt)) for r, cnt in buckets.items()}, len(cidx)))
                    if m > max_bc_m:
                        max_bc_m = m
                        bc_best_single = [(m, buckets, len(cidx))]
                    elif m == max_bc_m and len(bc_best_single) < 10:
                        bc_best_single.append((m, buckets, len(cidx)))

                # Total logical combinations evaluated for this (p, mode):
                # len(ene_aligns) * len(bc_aligns) * p
                tested += len(ene_aligns) * len(bc_aligns) * p

                # Exact full-consistency check over all consistent pairs x all phases 0..p-1
                for e_skips, e_map, e_len in ene_consistent:
                    for b_skips, b_map, b_len in bc_consistent:
                        for phase in range(p):
                            ok = True
                            overlap = 0
                            for r_b, k_b in b_map.items():
                                r_e = (r_b + phase) % p
                                if r_e in e_map:
                                    if e_map[r_e] != k_b:
                                        ok = False
                                        break
                                    overlap += 1
                            if ok:
                                tot = e_len + b_len
                                occupied = len(e_map) + len(b_map) - overlap
                                cons = tot - occupied
                                if tot > best_m or (tot == best_m and cons > best_cons):
                                    best_m, best_tot, best_cons = tot, tot, cons
                                    best_combo = (alpha_name, mode)
                                type_hits.append(
                                    (p, alpha_name, mode, tot, cons, len(e_skips) + len(b_skips), e_skips, b_skips, phase)
                                )

                # If no full hit yet for this mode, compute best partial match from top single alignments
                if best_m < 24:
                    for _, e_b, e_len in ene_best_single:
                        for _, b_b, b_len in bc_best_single:
                            for phase in range(p):
                                # Merge Counters
                                merged_m = 0
                                seen_e: set[int] = set()
                                for r_b, cnt_b in b_b.items():
                                    r_e = (r_b + phase) % p
                                    if r_e in e_b:
                                        seen_e.add(r_e)
                                        comb = e_b[r_e] + cnt_b
                                        merged_m += comb.most_common(1)[0][1]
                                    else:
                                        merged_m += cnt_b.most_common(1)[0][1]
                                for r_e, cnt_e in e_b.items():
                                    if r_e not in seen_e:
                                        merged_m += cnt_e.most_common(1)[0][1]
                                tot = e_len + b_len
                                if merged_m > best_m:
                                    best_m, best_tot = merged_m, tot
                                    best_cons = tot - len(e_b) - len(b_b) + len(seen_e)
                                    best_combo = (alpha_name, mode)

            best_per_p[p] = (best_m, best_tot, best_cons, best_combo[0], best_combo[1])

        results_by_type[skip_type] = {
            "hits": type_hits,
            "best_per_p": best_per_p,
            "n_ene": len(ene_aligns),
            "n_bc": len(bc_aligns),
        }

        print(f"--- Skip Model: {skip_type.upper()} (ENE aligns={len(ene_aligns)}, BC aligns={len(bc_aligns)}) ---")
        print(f"{'p':>2} | {'Best':>6} {'Cons':>4} {'Mode':>16} | {'FullHits':>8} {'MaxConsHit':>10} {'Trials':>10} {'E[random]':>10}")
        for p in range(2, 15):
            bm, btot, bcons, an, md = best_per_p[p]
            p_hits = [h for h in type_hits if h[0] == p]
            trials_p = len(ene_aligns) * len(bc_aligns) * p * len(STD_COMBOS)
            if p_hits:
                max_cons_hit = max(h[4] for h in p_hits)
                # Expected random full hits at max_cons_hit
                exp_rand = trials_p * (26.0 ** (-max_cons_hit))
                exp_str = f"{exp_rand:.2e}"
            else:
                max_cons_hit = 0
                exp_str = "-"
            print(
                f"{p:>2} | {bm:>2}/{btot:<2}  {bcons:>4} {f'{an}/{md[:4]}':>16} | "
                f"{len(p_hits):>8} {max_cons_hit:>10} {trials_p:>10,} {exp_str:>10}"
            )
        # Print any high-constraint full hits (cons >= 6)
        strong_hits = [h for h in type_hits if h[4] >= 6]
        if strong_hits:
            strong_hits.sort(key=lambda x: (-x[4], x[5], x[0]))
            print(f"  Strongest full hits (cons >= 6): {len(strong_hits)} found. Top 5:")
            for p, an, md, tot, cons, nsk, es, bs, ph in strong_hits[:5]:
                print(
                    f"    p={p:>2} {an}/{md:<8} {tot}/{tot} cons={cons} skips={nsk} "
                    f"ENE={es} BC={bs} phase={ph}"
                )
        else:
            print("  No full hits with constraints >= 6.")
        print()

    print(f"Total Part B1 logical alignments tested: {tested:,}")
    print()
    return {"tested": tested, "results_by_type": results_by_type}


# ---------------------------------------------------------------------------
# Part B2: 1..2 Null Deletions Outside Cribs — Periodic IoC Scan (p = 2..14)
# ---------------------------------------------------------------------------
def run_part_b2() -> dict:
    print("=" * 78)
    print("PART B2: 1..2 NULL DELETIONS IN K4 — PERIODIC IoC SCAN (p = 2..14)")
    print("=" * 78)

    baseline_ioc = index_of_coincidence(K4_CIPHERTEXT)
    base_pioc = {p: periodic_ioc(K4_CIPHERTEXT, p) for p in range(2, 15)}

    # 1-null deletions (all 97 positions)
    best_1null = (0.0, 0, -1)
    # 2-null deletions (outside cribs: 73 non-crib positions -> 2,628 pairs)
    non_crib = [
        i for i in range(N)
        if not (ENE_START <= i < ENE_START + len(ENE_PT) or BC_START <= i < BC_START + len(BC_PT))
    ]
    best_2null = (0.0, 0, (-1, -1))
    tested = 0

    for i in range(N):
        s = K4_CIPHERTEXT[:i] + K4_CIPHERTEXT[i + 1 :]
        for p in range(2, 15):
            tested += 1
            val = periodic_ioc(s, p)
            if val > best_1null[0]:
                best_1null = (val, p, i)

    for a, b in combinations(non_crib, 2):
        s = K4_CIPHERTEXT[:a] + K4_CIPHERTEXT[a + 1 : b] + K4_CIPHERTEXT[b + 1 :]
        for p in range(2, 15):
            tested += 1
            val = periodic_ioc(s, p)
            if val > best_2null[0]:
                best_2null = (val, p, (a, b))

    best_base_p = max(base_pioc, key=lambda p: base_pioc[p])
    print(f"Baseline K4 IoC (p=1): {baseline_ioc:.4f}")
    print(f"Baseline max periodic IoC (0 nulls, p=2..14): {base_pioc[best_base_p]:.4f} at p={best_base_p}")
    print(f"Best 1-null deletion periodic IoC (97 pos x 13 p):   {best_1null[0]:.4f} at p={best_1null[1]}, del={best_1null[2]}")
    print(f"Best 2-null deletion periodic IoC (2628 pairs x 13 p): {best_2null[0]:.4f} at p={best_2null[1]}, del={best_2null[2]}")
    print(f"Total Part B2 periodic IoC evaluations: {tested:,}")
    print("Note: Expected random max over ~34k trials of small cosets (len 6-7) is ~0.07-0.09; English is ~0.0667 avg.")
    print()

    return {
        "tested": tested,
        "baseline_ioc": baseline_ioc,
        "best_base": (base_pioc[best_base_p], best_base_p),
        "best_1null": best_1null,
        "best_2null": best_2null,
    }


def main() -> None:
    t0 = time.perf_counter()
    run_self_tests()
    print("[SELF-TEST PASSED] Synthetic 3-null gap shift & single-skip hold verified.\n")

    res_a1 = run_part_a1()
    res_a2 = run_part_a2()
    res_b1 = run_part_b1()
    res_b2 = run_part_b2()

    elapsed = time.perf_counter() - t0
    total_tested = res_a2["tested"] + res_b1["tested"] + res_b2["tested"]
    print("=" * 78)
    print(f"SUMMARY: Total evaluations = {total_tested:,} | Elapsed = {elapsed:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
