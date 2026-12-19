"""Experiment H01: Exhaustive Periodic Polyalphabetic Cipher Analysis for K4.

Tests periods p = 1..48 for:
1. Standard Vigenere, Beaufort, Variant Beaufort over STD_ALPHABET and KRYPTOS_ALPHABET
   (note: Vigenere over KRYPTOS_ALPHABET is mathematically equivalent to Quagmire III
   with the KRYPTOS alphabet).
2. General periodic monoalphabetic substitution (arbitrary bijection per residue class
   mod p), which simultaneously covers Quagmire I, II, III, IV (for ANY keyed alphabets),
   Porta, Gronsfeld, and all periodic polyalphabetic substitution ciphers.
3. For any periods surviving general periodic monoalphabetic substitution, checks
   colliding crib pairs, fixed-point/cycle consistency for arbitrary-alphabet Quagmire III,
   and periodic Index of Coincidence (IoC).
4. Computes exact maximum crib match counts (out of 24) for periods 1..48 (highlighting
   reasonable periods 1..26).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    periodic_ioc,
    recover_key_stream,
)

MAX_PERIOD = 48
REASONABLE_MAX_PERIOD = 26
CRIB_POSITIONS = sorted(CRIB_CHARS.keys())
TOTAL_CRIBS = len(CRIB_POSITIONS)


def analyze_classical_periodic(
    alphabet: str,
    mode: str,
    max_period: int = MAX_PERIOD,
) -> dict[int, dict]:
    """Exhaustively evaluate periodic Vigenere / Beaufort / Variant Beaufort for p=1..max_period."""
    crib_ct = "".join(K4_CIPHERTEXT[i] for i in CRIB_POSITIONS)
    crib_pt = "".join(CRIB_CHARS[i] for i in CRIB_POSITIONS)
    key_chars = recover_key_stream(crib_ct, crib_pt, alphabet=alphabet, mode=mode)
    pos_to_key = dict(zip(CRIB_POSITIONS, key_chars))

    results: dict[int, dict] = {}
    for p in range(1, max_period + 1):
        buckets: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for pos in CRIB_POSITIONS:
            buckets[pos % p].append((pos, pos_to_key[pos]))

        best_matches = 0
        conflicting_residues = 0
        colliding_residues = 0
        consistent_key_map: dict[int, str] = {}

        for r, items in buckets.items():
            if len(items) >= 2:
                colliding_residues += 1
            counts = Counter(k for _, k in items)
            top_key, top_count = counts.most_common(1)[0]
            best_matches += top_count
            consistent_key_map[r] = top_key
            if len(counts) > 1:
                conflicting_residues += 1

        results[p] = {
            "period": p,
            "best_matches": best_matches,
            "conflicts": TOTAL_CRIBS - best_matches,
            "conflicting_residues": conflicting_residues,
            "colliding_residues": colliding_residues,
            "consistent": best_matches == TOTAL_CRIBS,
            "key_map": consistent_key_map,
        }
    return results


def _max_matching_in_residue(pairs: list[tuple[str, str]]) -> int:
    """Exact max number of crib positions satisfiable by a bijection in one residue class."""
    edge_weights = Counter(pairs)
    # Group edges by ciphertext letter
    ct_letters = sorted({c for c, _ in edge_weights})
    adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (c, p), w in edge_weights.items():
        adj[c].append((p, w))

    # Branch-and-bound / DFS over small bipartite graph (<= 24 edges)
    best = 0
    used_pt: set[str] = set()

    # Precompute optimistic upper bound from remaining ct letters
    max_per_ct = [max(w for _, w in adj[c]) for c in ct_letters]
    suffix_bound = [0] * (len(ct_letters) + 1)
    for idx in range(len(ct_letters) - 1, -1, -1):
        suffix_bound[idx] = suffix_bound[idx + 1] + max_per_ct[idx]

    def dfs(idx: int, current: int) -> None:
        nonlocal best
        if current + suffix_bound[idx] <= best:
            return
        if idx == len(ct_letters):
            if current > best:
                best = current
            return
        c = ct_letters[idx]
        # Option 1: match c with one of its observed pt letters
        for p, w in adj[c]:
            if p not in used_pt:
                used_pt.add(p)
                dfs(idx + 1, current + w)
                used_pt.remove(p)
        # Option 2: leave c unmatched (mapped to an unobserved pt letter)
        dfs(idx + 1, current)

    dfs(0, 0)
    return best


def analyze_general_periodic_mono(max_period: int = MAX_PERIOD) -> dict[int, dict]:
    """Exhaustively test general periodic monoalphabetic substitution for p=1..max_period.

    A residue class r = i % p has a conflict iff:
      - Same ciphertext letter maps to >= 2 distinct plaintext letters (ct_conflict), OR
      - Same plaintext letter maps to >= 2 distinct ciphertext letters (pt_conflict).
    """
    results: dict[int, dict] = {}
    for p in range(1, max_period + 1):
        buckets: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
        for pos in CRIB_POSITIONS:
            buckets[pos % p].append((pos, K4_CIPHERTEXT[pos], CRIB_CHARS[pos]))

        ct_conflicts: list[tuple[int, str, list[tuple[int, str]]]] = []
        pt_conflicts: list[tuple[int, str, list[tuple[int, str]]]] = []
        colliding_details: list[tuple[int, list[tuple[int, str, str]]]] = []
        best_matches = 0
        quag3_fixed_point_conflict = False

        for r, items in sorted(buckets.items()):
            pairs = [(c, pt) for _, c, pt in items]
            best_matches += _max_matching_in_residue(pairs)

            if len(items) >= 2:
                colliding_details.append((r, items))

            c_to_p: dict[str, set[str]] = defaultdict(set)
            p_to_c: dict[str, set[str]] = defaultdict(set)
            for pos, c, pt in items:
                c_to_p[c].add(pt)
                p_to_c[pt].add(c)

            for c, pts in c_to_p.items():
                if len(pts) > 1:
                    ct_conflicts.append(
                        (r, c, [(pos, pt) for pos, ch, pt in items if ch == c])
                    )
            for pt, cs in p_to_c.items():
                if len(cs) > 1:
                    pt_conflicts.append(
                        (r, pt, [(pos, ch) for pos, ch, p_ch in items if p_ch == pt])
                    )

            # Arbitrary-alphabet Quagmire III fixed-point check:
            # In any cyclic shift k_r of any 26-letter alphabet, either ALL pairs are fixed
            # points (k_r == 0) or NO pair is a fixed point (k_r != 0).
            has_fixed = any(c == pt for _, c, pt in items)
            has_non_fixed = any(c != pt for _, c, pt in items)
            if has_fixed and has_non_fixed:
                quag3_fixed_point_conflict = True

        consistent = (len(ct_conflicts) == 0) and (len(pt_conflicts) == 0)
        results[p] = {
            "period": p,
            "consistent": consistent,
            "best_matches": best_matches,
            "ct_conflicts": ct_conflicts,
            "pt_conflicts": pt_conflicts,
            "total_conflict_rules": len(ct_conflicts) + len(pt_conflicts),
            "colliding_residues": len(colliding_details),
            "colliding_details": colliding_details,
            "quag3_fixed_point_conflict": quag3_fixed_point_conflict,
            "ioc": periodic_ioc(K4_CIPHERTEXT, p),
        }
    return results


def main() -> None:
    print("=" * 78)
    print("Experiment H01: Exhaustive Periodic Polyalphabetic Cipher Analysis (p = 1..48)")
    print("=" * 78)
    print(f"K4 length: {len(K4_CIPHERTEXT)} | Crib positions: {TOTAL_CRIBS}")
    print(
        "Crib fixed points (CT == PT): "
        f"{[(i, K4_CIPHERTEXT[i]) for i in CRIB_POSITIONS if K4_CIPHERTEXT[i] == CRIB_CHARS[i]]}"
    )
    print()

    # 1. Classical periodic ciphers (Vigenere, Beaufort, Variant Beaufort) over STD & KRYPTOS
    configs = [
        ("STD", STD_ALPHABET, "vigenere", "Vigenere (STD)"),
        ("STD", STD_ALPHABET, "beaufort", "Beaufort (STD)"),
        ("STD", STD_ALPHABET, "variant", "Variant Beaufort (STD)"),
        ("KRYPTOS", KRYPTOS_ALPHABET, "vigenere", "Vigenere / Quagmire III (KRYPTOS)"),
        ("KRYPTOS", KRYPTOS_ALPHABET, "beaufort", "Beaufort (KRYPTOS)"),
        ("KRYPTOS", KRYPTOS_ALPHABET, "variant", "Variant Beaufort (KRYPTOS)"),
    ]

    classical_results: dict[str, dict[int, dict]] = {}
    print("--- 1. Classical Periodic Ciphers (p = 1..48) ---")
    for _, alpha, mode, label in configs:
        res = analyze_classical_periodic(alpha, mode, MAX_PERIOD)
        classical_results[label] = res
        surviving_all = [p for p in range(1, MAX_PERIOD + 1) if res[p]["consistent"]]
        surviving_26 = [p for p in range(1, REASONABLE_MAX_PERIOD + 1) if res[p]["consistent"]]
        best_26_entry = max(
            (res[p] for p in range(1, REASONABLE_MAX_PERIOD + 1)),
            key=lambda d: (d["best_matches"], -d["period"]),
        )
        best_48_entry = max(
            (res[p] for p in range(1, MAX_PERIOD + 1)),
            key=lambda d: (d["best_matches"], -d["period"]),
        )
        print(f"{label:35s} | surviving(1..26): {surviving_26} | surviving(1..48): {surviving_all}")
        print(
            f"  {'':33s} | best(1..26): {best_26_entry['best_matches']:2d}/24 at p={best_26_entry['period']:2d}"
            f" | best(1..48): {best_48_entry['best_matches']:2d}/24 at p={best_48_entry['period']:2d}"
        )

    # Top-5 periods in 1..26 across all 6 classical models
    print("\nTop periodic classical scores in p = 1..26:")
    all_26 = []
    for label, res in classical_results.items():
        for p in range(1, REASONABLE_MAX_PERIOD + 1):
            all_26.append((res[p]["best_matches"], -p, label, p))
    all_26.sort(reverse=True)
    for matches, _, label, p in all_26[:12]:
        print(f"  p={p:2d} | {matches:2d}/24 | {label}")

    # 2. General periodic monoalphabetic substitution
    print("\n--- 2. General Periodic Monoalphabetic Substitution (Quagmire I-IV, Porta, etc.) ---")
    gen_res = analyze_general_periodic_mono(MAX_PERIOD)
    ruled_out_all = [p for p in range(1, MAX_PERIOD + 1) if not gen_res[p]["consistent"]]
    surviving_gen_all = [p for p in range(1, MAX_PERIOD + 1) if gen_res[p]["consistent"]]
    surviving_gen_26 = [p for p in range(1, REASONABLE_MAX_PERIOD + 1) if gen_res[p]["consistent"]]
    print(f"Ruled out (p=1..48) [{len(ruled_out_all)} periods]: {ruled_out_all}")
    print(f"Surviving (p=1..26) [{len(surviving_gen_26)} periods]: {surviving_gen_26}")
    print(f"Surviving (p=1..48) [{len(surviving_gen_all)} periods]: {surviving_gen_all}")

    print("\nDetailed breakdown for p = 1..26 (General Periodic Monoalphabetic):")
    for p in range(1, REASONABLE_MAX_PERIOD + 1):
        d = gen_res[p]
        status = "SURVIVES" if d["consistent"] else "RULED_OUT"
        print(
            f"  p={p:2d} | {status:9s} | max_crib={d['best_matches']:2d}/24 "
            f"| ct_conf={len(d['ct_conflicts']):2d} pt_conf={len(d['pt_conflicts']):2d} "
            f"| colliding_res={d['colliding_residues']:2d} | IoC={d['ioc']:.4f}"
        )

    print("\n--- 3. Inspection of Surviving General Periodic Monoalphabetic Periods (p = 1..48) ---")
    for p in surviving_gen_all:
        d = gen_res[p]
        classical_ok = [
            label for label, res in classical_results.items() if res[p]["consistent"]
        ]
        # Compute best classical match at this period
        best_cls = max(
            (res[p]["best_matches"], label) for label, res in classical_results.items()
        )
        print(
            f"  p={p:2d} | colliding_residues={d['colliding_residues']:2d} "
            f"| IoC={d['ioc']:.4f} | quag3_fp_conflict={d['quag3_fixed_point_conflict']} "
            f"| classical_consistent={classical_ok if classical_ok else 'NONE'} "
            f"| best_classical={best_cls[0]}/24 ({best_cls[1]})"
        )
        # Show colliding residue classes for p <= 26 or when classical_ok
        if p <= REASONABLE_MAX_PERIOD or classical_ok:
            for r, items in d["colliding_details"]:
                pairs_str = ", ".join(f"pos {pos}: {c}->{pt}" for pos, c, pt in items)
                print(f"      res {r:2d}: {pairs_str}")


if __name__ == "__main__":
    main()
