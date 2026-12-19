"""Experiment H00: Baseline statistics & crib keystream analysis for Kryptos K4."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import gcd
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    autocorrelation,
    index_of_coincidence,
    letter_counts,
    periodic_ioc,
    recover_key_stream,
)


def find_repeated_ngrams(text: str, n: int) -> dict[str, list[int]]:
    """Find all n-grams occurring at least twice, returning {ngram: [0-idx positions]}."""
    positions: dict[str, list[int]] = defaultdict(list)
    for i in range(len(text) - n + 1):
        positions[text[i : i + n]].append(i)
    return {gram: pos for gram, pos in positions.items() if len(pos) >= 2}


def find_arithmetic_runs(shifts: list[int], mod: int = 26, min_len: int = 3) -> list[tuple[int, int, int]]:
    """Find maximal contiguous runs of length >= min_len with constant step mod `mod`.

    Returns list of (start_offset, length, step).
    """
    if len(shifts) < min_len:
        return []
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < len(shifts) - 1:
        step = (shifts[i + 1] - shifts[i]) % mod
        j = i + 2
        while j < len(shifts) and (shifts[j] - shifts[j - 1]) % mod == step:
            j += 1
        length = j - i
        if length >= min_len:
            runs.append((i, length, step))
            i = j - 1
        else:
            i += 1
    return runs


def check_periodic_consistency(
    key_map: dict[int, int],
    max_period: int = 48,
) -> list[tuple[int, int, int]]:
    """For periods 1..max_period, return (period, total_pairs, conflict_pairs)."""
    positions = sorted(key_map.keys())
    results: list[tuple[int, int, int]] = []
    for p in range(1, max_period + 1):
        buckets: dict[int, list[int]] = defaultdict(list)
        for pos in positions:
            buckets[pos % p].append(pos)
        total_pairs = 0
        conflicts = 0
        for group in buckets.values():
            if len(group) < 2:
                continue
            for a_idx in range(len(group)):
                for b_idx in range(a_idx + 1, len(group)):
                    total_pairs += 1
                    if key_map[group[a_idx]] != key_map[group[b_idx]]:
                        conflicts += 1
        results.append((p, total_pairs, conflicts))
    return results


def main() -> None:
    ct = K4_CIPHERTEXT
    n = len(ct)
    print("=" * 78)
    print("H00: Kryptos K4 Baseline Statistics & Crib Keystream Analysis")
    print("=" * 78)
    print(f"Ciphertext length : {n}")
    print(f"Ciphertext        : {ct}")
    print()

    # 1. Overall IoC and letter frequency distribution
    ioc = index_of_coincidence(ct)
    counts = letter_counts(ct)
    missing = [ch for ch in STD_ALPHABET if counts.get(ch, 0) == 0]
    sorted_desc = sorted(
        [(ch, counts.get(ch, 0)) for ch in STD_ALPHABET],
        key=lambda x: (-x[1], x[0]),
    )
    sorted_asc = sorted(
        [(ch, counts.get(ch, 0)) for ch in STD_ALPHABET],
        key=lambda x: (x[1], x[0]),
    )
    # Chi-squared vs uniform (expected = 97/26)
    expected_uniform = n / 26.0
    chi2_uniform = sum(((counts.get(ch, 0) - expected_uniform) ** 2) / expected_uniform for ch in STD_ALPHABET)

    print("1. OVERALL STATISTICS & LETTER FREQUENCIES")
    print("-" * 78)
    print(f"Overall IoC          : {ioc:.6f}  (English ~0.0667, Random ~0.0385)")
    print(f"Unique letters       : {len(counts)} / 26")
    print(f"Missing letters      : {missing if missing else 'None'}")
    print(f"Chi2 vs uniform      : {chi2_uniform:.3f} (df=25, expected ~25.0)")
    print("Most frequent (top 6): " + ", ".join(f"{ch}:{c}" for ch, c in sorted_desc[:6]))
    print("Least frequent (bot6): " + ", ".join(f"{ch}:{c}" for ch, c in sorted_asc[:6]))
    print("Full frequency table :")
    print("  " + " ".join(f"{ch}:{counts.get(ch, 0)}" for ch in STD_ALPHABET[:13]))
    print("  " + " ".join(f"{ch}:{counts.get(ch, 0)}" for ch in STD_ALPHABET[13:]))
    print()

    # 2. Periodic IoC for periods 1..48
    p_iocs = [(p, periodic_ioc(ct, p)) for p in range(1, 49)]
    top5_all = sorted(p_iocs, key=lambda x: (-x[1], x[0]))[:5]
    top5_p2_24 = sorted([x for x in p_iocs if 2 <= x[0] <= 24], key=lambda x: (-x[1], x[0]))[:5]
    top5_p2_16 = sorted([x for x in p_iocs if 2 <= x[0] <= 16], key=lambda x: (-x[1], x[0]))[:5]

    print("2. PERIODIC IoC (periods 1..48)")
    print("-" * 78)
    print("Top 5 (periods 1..48):")
    for p, val in top5_all:
        print(f"  period {p:2d}: IoC = {val:.6f}  (avg coset len {n / p:.2f})")
    print("Top 5 (periods 2..24, excluding tiny cosets):")
    for p, val in top5_p2_24:
        print(f"  period {p:2d}: IoC = {val:.6f}  (avg coset len {n / p:.2f})")
    print("Top 5 (periods 2..16):")
    for p, val in top5_p2_16:
        print(f"  period {p:2d}: IoC = {val:.6f}  (avg coset len {n / p:.2f})")
    print()

    # 3. Autocorrelation (lags 1..48) & Kasiski repeated n-grams
    ac = autocorrelation(ct, max_lag=48)
    top5_ac = sorted(ac, key=lambda x: (-x[1], x[0]))[:5]

    print("3. AUTOCORRELATION (lags 1..48) & KASISKI N-GRAMS")
    print("-" * 78)
    print("Top 5 autocorrelation lags:")
    for lag, matches in top5_ac:
        expected = (n - lag) / 26.0
        print(f"  lag {lag:2d}: {matches:2d} matches  (expected random: {expected:.2f}, ratio: {matches / expected:.2f}x)")

    for gram_len in (4, 3, 2):
        reps = find_repeated_ngrams(ct, gram_len)
        print(f"\nRepeated {gram_len}-grams (count = {len(reps)}):")
        if not reps:
            print("  None")
            continue
        spacings: list[int] = []
        for gram, pos_list in sorted(reps.items(), key=lambda x: (-len(x[1]), x[0])):
            diffs = [pos_list[i + 1] - pos_list[i] for i in range(len(pos_list) - 1)]
            spacings.extend(diffs)
            print(f"  {gram}: positions={pos_list}, spacings={diffs}")
        if gram_len >= 3 and spacings:
            overall_gcd = spacings[0]
            for d in spacings[1:]:
                overall_gcd = gcd(overall_gcd, d)
            print(f"  GCD of {gram_len}-gram spacings: {overall_gcd}")
        if gram_len == 2 and spacings:
            factor_counts: Counter[int] = Counter()
            for d in spacings:
                for f in range(2, 25):
                    if d % f == 0:
                        factor_counts[f] += 1
            print(
                "  Most common bigram spacing factors (2..24): "
                + ", ".join(f"{f}:{c}" for f, c in factor_counts.most_common(8))
            )
    print()

    # 4. Self-encrypting letters in cribs
    print("4. SELF-ENCRYPTING LETTERS IN CRIBS (CT[i] == PT[i])")
    print("-" * 78)
    self_enc = [(pos, ch) for pos, ch in sorted(CRIB_CHARS.items()) if ct[pos] == ch]
    print(f"Count: {len(self_enc)} / {len(CRIB_CHARS)}")
    for pos, ch in self_enc:
        print(f"  0-idx {pos:2d} (1-idx {pos + 1:2d}): CT='{ct[pos]}' == PT='{ch}'")
    print()

    # 5. Crib keystreams across all 6 (alphabet x mode) combinations
    print("5. CRIB KEYSTREAMS (2 ALPHABETS x 3 MODES)")
    print("-" * 78)
    alphabets = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
    ]
    modes = ["vigenere", "beaufort", "variant"]

    for alpha_name, alpha in alphabets:
        alpha_idx = {ch: i for i, ch in enumerate(alpha)}
        for mode in modes:
            print(f"\n--- {alpha_name} / {mode} ---")
            full_key_map: dict[int, int] = {}
            full_key_char: dict[int, str] = {}
            for start, word in sorted(CRIBS.items()):
                ct_seg = ct[start : start + len(word)]
                ks = recover_key_stream(ct_seg, word, alphabet=alpha, mode=mode)
                shifts = [alpha_idx[ch] for ch in ks]
                for offset, (kch, kval) in enumerate(zip(ks, shifts)):
                    full_key_map[start + offset] = kval
                    full_key_char[start + offset] = kch
                runs = find_arithmetic_runs(shifts, mod=26, min_len=3)
                diffs = [(shifts[i + 1] - shifts[i]) % 26 for i in range(len(shifts) - 1)]
                print(f"  [{start:2d}..{start + len(word) - 1:2d}] {word:13s} (CT={ct_seg})")
                print(f"    Key chars : {ks}")
                print(f"    Key shifts: {shifts}")
                print(f"    1st diffs : {diffs}")
                if runs:
                    print(f"    Arith runs (>=3): {runs}")

            # Repeated key letters across all 24 crib positions
            key_positions: dict[str, list[int]] = defaultdict(list)
            for pos, kch in sorted(full_key_char.items()):
                key_positions[kch].append(pos)
            repeated_keys = {k: v for k, v in key_positions.items() if len(v) >= 2}
            rep_summary = ", ".join(
                f"{k}({alpha_idx[k]}):{pos_list}"
                for k, pos_list in sorted(repeated_keys.items(), key=lambda x: (-len(x[1]), x[0]))
            )
            print(f"  Repeated key chars ({len(repeated_keys)} letters, {len(key_positions)} unique / 24): {rep_summary}")

            # Check periodic consistency across 24 crib positions for p=1..48
            p_cons = check_periodic_consistency(full_key_map, max_period=48)
            zero_conflict_with_pairs = [(p, tot) for p, tot, conf in p_cons if conf == 0 and tot > 0]
            zero_conflict_no_pairs = [p for p, tot, conf in p_cons if tot == 0]
            best_low_conflict = sorted(
                [(p, tot, conf, tot - conf) for p, tot, conf in p_cons if tot > 0],
                key=lambda x: (x[2], -x[3], x[0]),
            )[:5]
            print(
                f"  Periodic consistency (p=1..48): "
                f"0-conflict periods (with >=1 pair) = {zero_conflict_with_pairs}"
            )
            if zero_conflict_no_pairs:
                print(f"  Periods with 0 crib pairs (vacuously consistent): {zero_conflict_no_pairs}")
            print(
                "  Lowest-conflict periods (p, pairs, conflicts, matches): "
                + ", ".join(f"p={p}({m}/{tot}, conf={c})" for p, tot, c, m in best_low_conflict)
            )


if __name__ == "__main__":
    main()
