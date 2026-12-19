"""Experiment H44: Statistical Deep-Dive on H00's Two Anomalies.

Rigorous Monte Carlo (100,000 trials) and exact analytical verification of the
only two statistical anomalies flagged in H00:
  A. Lag-7 Autocorrelation 2.60x Spike (9/90 matches in K4 ciphertext)
  B. STD/Beaufort Keystream Anomalies (`KKK` triple, 12/24 unique letters,
     max letter frequency 5 for `K`, elevated IoC)
  C. Structural Follow-Up on the STD/Beaufort 24-char keystream (circular arc
     length 20/26 exact probability, look-elsewhere correction across 6 modes,
     and English-likeness check).
"""

from __future__ import annotations

from collections import Counter
from math import comb
from pathlib import Path
import sys
import time

import numpy as np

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
    chi_squared_english,
    index_of_coincidence,
    monogram_log_likelihood,
    recover_key_stream,
)

N_TRIALS = 100_000
BATCH_SIZE = 5_000
SEED = 44


def k4_sculpture_coord(idx: int) -> tuple[int, int]:
    """Return 1-indexed (row, col) on the Kryptos sculpture (Rows 25-28, 31 cols).

    Row 25: idx 0..3   -> cols 28..31 ("OBKR")
    Row 26: idx 4..34  -> cols  1..31
    Row 27: idx 35..65 -> cols  1..31
    Row 28: idx 66..96 -> cols  1..31
    """
    if idx < 4:
        return (25, 28 + idx)
    offset = idx - 4
    return (26 + offset // 31, 1 + offset % 31)


def crib_label(idx: int) -> str:
    """Return crib membership description for 0-indexed K4 position."""
    if 21 <= idx <= 33:
        return f"EASTNORTHEAST[{idx - 21}]='{CRIB_CHARS[idx]}'"
    if 63 <= idx <= 73:
        return f"BERLINCLOCK[{idx - 63}]='{CRIB_CHARS[idx]}'"
    return "-"


def exact_binom_tail(n: int, k_min: int, p: float) -> float:
    """Exact P(Bin(n, p) >= k_min)."""
    return sum(comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k)) for k in range(k_min, n + 1))


def exact_circular_arc_prob(n: int, m: int, arc_len: int) -> float:
    """Exact probability that n i.i.d. Uniform(Z_m) draws lie in a circular arc of length <= arc_len.

    Equivalently, there exists a contiguous circular gap of >= g = m - arc_len empty slots.
    Derived by inclusion-exclusion over disjoint empty-run start blocks of size w = g + 1
    (1 occupied slot immediately followed by g empty slots).
    """
    g = m - arc_len
    if g <= 0:
        return 1.0
    w = g + 1
    max_k = m // w
    total = 0.0
    for k in range(1, max_k + 1):
        ways = (m * comb(m - k * w + k - 1, k - 1)) // k
        # Prob that k*g slots are empty AND k specific boundary slots are all non-empty
        fk = 0.0
        for j in range(k + 1):
            rem = m - k * g - j
            if rem < 0:
                continue
            fk += ((-1) ** j) * comb(k, j) * ((rem / m) ** n)
        total += ((-1) ** (k - 1)) * ways * fk
    return total


def min_circular_arc_length(vals: np.ndarray, m: int = 26) -> int:
    """Minimum contiguous circular arc length on Z_m covering all values in `vals`."""
    uniq = np.sort(np.unique(vals))
    if len(uniq) <= 1:
        return len(uniq)
    gaps = np.diff(uniq) - 1
    wrap_gap = (m - 1 - uniq[-1]) + uniq[0]
    max_gap = int(max(int(gaps.max()), int(wrap_gap)))
    return m - max_gap


def batch_min_circular_arc(arr: np.ndarray, m: int = 26) -> np.ndarray:
    """Vectorized minimum circular arc length on Z_m for shape (B, n) uint8 array."""
    B = arr.shape[0]
    present = np.zeros((B, m), dtype=np.bool_)
    rows = np.arange(B)[:, None]
    present[rows, arr] = True
    # Duplicate horizontally to measure circular empty runs
    doubled = np.concatenate([present, present], axis=1)
    max_gap = np.zeros(B, dtype=np.int32)
    cur_gap = np.zeros(B, dtype=np.int32)
    for col in range(2 * m):
        is_empty = ~doubled[:, col]
        cur_gap = np.where(is_empty, cur_gap + 1, 0)
        max_gap = np.maximum(max_gap, cur_gap)
    max_gap = np.minimum(max_gap, m)
    return m - max_gap


def batch_keystream_metrics(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute keystream metrics for a batch of shape (B, 24) uint8 values in 0..25.

    Returns:
      unique_cnt: (B,) number of unique symbols in 24 chars
      max_freq:   (B,) maximum symbol frequency in 24 chars
      ioc:        (B,) index of coincidence of 24 chars
      triple_seg: (B,) bool, has AAA within seg1 (0..12) or seg2 (13..23)
      triple_all: (B,) bool, has AAA anywhere in concatenated 0..23
      arc_len:    (B,) minimum circular arc length on Z_26
    """
    B, L = arr.shape
    # Counts per symbol (B, 26)
    counts = np.zeros((B, 26), dtype=np.int32)
    for c in range(26):
        counts[:, c] = np.sum(arr == c, axis=1)

    unique_cnt = np.sum(counts > 0, axis=1)
    max_freq = np.max(counts, axis=1)
    ioc = np.sum(counts * (counts - 1), axis=1) / float(L * (L - 1))

    # Consecutive triples
    eq_triple = (arr[:, :-2] == arr[:, 1:-1]) & (arr[:, 1:-1] == arr[:, 2:])
    triple_all = np.any(eq_triple, axis=1)
    # Disjoint segments: 0..12 (triple starts 0..10) and 13..23 (triple starts 13..21)
    # Exclude starts 11 and 12 which cross the 12|13 boundary
    seg_mask = np.ones(L - 2, dtype=np.bool_)
    seg_mask[11] = False
    seg_mask[12] = False
    triple_seg = np.any(eq_triple[:, seg_mask], axis=1)

    arc_len = batch_min_circular_arc(arr, m=26)
    return unique_cnt, max_freq, ioc, triple_seg, triple_all, arc_len


def run_part_a(rng: np.random.Generator) -> dict[str, float]:
    """Part A: Lag-7 Autocorrelation Deep-Dive."""
    ct = K4_CIPHERTEXT
    n = len(ct)
    k4_arr = np.array([ord(ch) - 65 for ch in ct], dtype=np.uint8)

    print("=" * 78)
    print("PART A: LAG-7 AUTOCORRELATION DEEP-DIVE")
    print("=" * 78)

    # 1. Exact 9 matching pairs at lag 7
    pairs = [(i, i + 7, ct[i]) for i in range(n - 7) if ct[i] == ct[i + 7]]
    obs_lag7 = len(pairs)
    expected_lag7 = (n - 7) / 26.0
    obs_ratio7 = obs_lag7 / expected_lag7

    ac_all = autocorrelation(ct, max_lag=48)
    obs_max_matches = max(m for _, m in ac_all)
    obs_max_ratio = max(m / ((n - lag) / 26.0) for lag, m in ac_all)

    print(f"Observed lag-7 matches : {obs_lag7} / {n - 7} (expected uniform: {expected_lag7:.3f}, ratio: {obs_ratio7:.2f}x)")
    print(f"Max matches (lags 1..48): {obs_max_matches} (at lag 7)")
    print(f"Max ratio   (lags 1..48): {obs_max_ratio:.2f}x")
    print()
    print(f"Exact {obs_lag7} matching pairs (i, i+7) in K4:")
    print(f"  {'#':>2}  {'i':>2}  {'i+7':>3}  {'Ch':>2}  {'Row(i),Col':>10}  {'Row(i+7),Col':>12}  {'SameRow?':>8}  {'Crib(i)':>22}  {'Crib(i+7)':>22}")
    print("  " + "-" * 96)

    in_ene = 0
    in_bc = 0
    same_row_cnt = 0
    row_pair_counts: Counter[tuple[int, int]] = Counter()
    for idx_num, (i, j, ch) in enumerate(pairs, 1):
        r1, c1 = k4_sculpture_coord(i)
        r2, c2 = k4_sculpture_coord(j)
        same_r = r1 == r2
        if same_r:
            same_row_cnt += 1
        row_pair_counts[(r1, r2)] += 1
        l1 = crib_label(i)
        l2 = crib_label(j)
        if 21 <= i <= 33 or 21 <= j <= 33:
            in_ene += 1
        if 63 <= i <= 73 or 63 <= j <= 73:
            in_bc += 1
        print(
            f"  {idx_num:2d}  {i:2d}  {j:3d}   {ch}   R{r1:2d},C{c1:02d}      R{r2:2d},C{c2:02d}       "
            f"{'YES' if same_r else 'NO ':>5}     {l1:>22}  {l2:>22}"
        )

    print()
    print(f"Crib overlap summary   : {in_ene} pairs touch EASTNORTHEAST (21..33), {in_bc} pairs touch BERLINCLOCK (63..73)")
    print(f"Sculpture row summary  : {same_row_cnt}/{obs_lag7} pairs on same row; row-pair distribution = {dict(sorted(row_pair_counts.items()))}")
    print(f"  (Baseline: out of 90 lag-7 pairs in K4, {sum(1 for i in range(90) if k4_sculpture_coord(i)[0] == k4_sculpture_coord(i+7)[0])}/90 are on the same row)")
    print()

    # 2. 100,000-trial Monte Carlo under BOTH null models
    expected_vec = np.array([(n - lag) / 26.0 for lag in range(1, 49)], dtype=np.float64)

    results: dict[str, float] = {}
    for model_name in ("K4_Multiset_Shuffle", "Uniform_Random_97"):
        cnt_lag7 = 0
        cnt_max_matches = 0
        cnt_max_ratio = 0
        sum_lag7 = 0
        sum_max_matches = 0

        for _ in range(N_TRIALS // BATCH_SIZE):
            if model_name == "K4_Multiset_Shuffle":
                base = np.broadcast_to(k4_arr, (BATCH_SIZE, n))
                X = rng.permuted(base, axis=1)
            else:
                X = rng.integers(0, 26, size=(BATCH_SIZE, n), dtype=np.uint8)

            max_m = np.zeros(BATCH_SIZE, dtype=np.int32)
            max_r = np.zeros(BATCH_SIZE, dtype=np.float64)
            for lag in range(1, 49):
                m = np.sum(X[:, :-lag] == X[:, lag:], axis=1)
                if lag == 7:
                    cnt_lag7 += int(np.sum(m >= obs_lag7))
                    sum_lag7 += int(np.sum(m))
                max_m = np.maximum(max_m, m)
                r = m / expected_vec[lag - 1]
                max_r = np.maximum(max_r, r)

            cnt_max_matches += int(np.sum(max_m >= obs_lag7))
            cnt_max_ratio += int(np.sum(max_r >= obs_ratio7 - 1e-12))
            sum_max_matches += int(np.sum(max_m))

        p_single = cnt_lag7 / N_TRIALS
        p_lee_matches = cnt_max_matches / N_TRIALS
        p_lee_ratio = cnt_max_ratio / N_TRIALS
        results[f"{model_name}_p_single"] = p_single
        results[f"{model_name}_p_lee_matches"] = p_lee_matches
        results[f"{model_name}_p_lee_ratio"] = p_lee_ratio

        print(f"Monte Carlo ({N_TRIALS:,} trials) — {model_name}:")
        print(f"  Mean lag-7 matches                 : {sum_lag7 / N_TRIALS:.3f}")
        print(f"  Mean max matches across lags 1..48 : {sum_max_matches / N_TRIALS:.3f}")
        print(f"  Single-lag  P(matches(lag=7) >= 9) : {p_single:.5f}  ({cnt_lag7:,} / {N_TRIALS:,})")
        print(f"  LEE-48      P(max_lag matches >= 9): {p_lee_matches:.5f}  ({cnt_max_matches:,} / {N_TRIALS:,})")
        print(f"  LEE-48      P(max_lag ratio >=2.60): {p_lee_ratio:.5f}  ({cnt_max_ratio:,} / {N_TRIALS:,})")
        print()

    exact_p7 = exact_binom_tail(90, 9, 1.0 / 26.0)
    print(f"Analytical check (Binomial(90, 1/26) >= 9) : {exact_p7:.5f}")
    print(f"Naive Bonferroni 48 * p_single (Uniform)   : {min(1.0, 48 * exact_p7):.5f}")
    print()
    return results


def run_part_b_and_c(rng: np.random.Generator) -> dict[str, float]:
    """Parts B & C: STD/Beaufort Keystream Deep-Dive & Structural Follow-Up."""
    ct = K4_CIPHERTEXT
    crib_positions = sorted(CRIB_CHARS.keys())
    pt_str = "".join(CRIB_CHARS[p] for p in crib_positions)
    ct_crib_str = "".join(ct[p] for p in crib_positions)

    alphabets = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]
    modes = ["vigenere", "beaufort", "variant"]

    print("=" * 78)
    print("PART B: STD/BEAUFORT `KKK` & 12-UNIQUE-LETTERS DEEP-DIVE")
    print("=" * 78)

    # 1. Observed metrics across all 6 (alphabet x mode) combinations
    print("Observed 24-char crib keystream metrics across all 6 (Alphabet x Mode):")
    print(f"  {'Mode':<18} {'Keystream (13 + 11)':<26} {'Uniq':>4} {'MaxF':>4} {'IoC':>8} {'TripSeg':>7} {'ArcLen':>6}")
    print("  " + "-" * 78)

    obs_std_beau = {}
    for alpha_name, alpha in alphabets:
        a2i = {ch: i for i, ch in enumerate(alpha)}
        for mode in modes:
            ks1 = recover_key_stream(ct[21:34], CRIBS[21], alphabet=alpha, mode=mode)
            ks2 = recover_key_stream(ct[63:74], CRIBS[63], alphabet=alpha, mode=mode)
            ks = ks1 + ks2
            arr = np.array([[a2i[ch] for ch in ks]], dtype=np.uint8)
            uniq, maxf, ioc, tseg, tall, arc = batch_keystream_metrics(arr)
            label = f"{alpha_name}/{mode}"
            print(
                f"  {label:<18} {ks1} {ks2}  {int(uniq[0]):4d} {int(maxf[0]):4d} "
                f"{float(ioc[0]):8.5f} {'YES' if tseg[0] else 'no':>7} {int(arc[0]):6d}"
            )
            if label == "STD/beaufort":
                obs_std_beau = {
                    "ks1": ks1,
                    "ks2": ks2,
                    "ks": ks,
                    "shifts": [a2i[ch] for ch in ks],
                    "uniq": int(uniq[0]),
                    "maxf": int(maxf[0]),
                    "ioc": float(ioc[0]),
                    "tseg": bool(tseg[0]),
                    "tall": bool(tall[0]),
                    "arc": int(arc[0]),
                }
    print()

    obs_uniq = obs_std_beau["uniq"]
    obs_maxf = obs_std_beau["maxf"]
    obs_ioc = obs_std_beau["ioc"]
    obs_arc = obs_std_beau["arc"]

    # Precompute integer mappings for exact coupled 6-mode simulation (int16 to avoid uint8 underflow)
    std_pt = np.array([STD_ALPHABET.index(ch) for ch in pt_str], dtype=np.int16)
    kry_pt = np.array([KRYPTOS_ALPHABET.index(ch) for ch in pt_str], dtype=np.int16)
    # Map STD index (0..25) -> KRYPTOS index (0..25)
    std_to_kry = np.array([KRYPTOS_ALPHABET.index(ch) for ch in STD_ALPHABET], dtype=np.int16)

    # Note: In both STD and KRYPTOS, variant_key = (-vigenere_key) % 26, which is a
    # bijection on Z_26 (so unique, maxf, ioc, triple are IDENTICAL to vigenere, and
    # circular arc length is ALSO invariant under reflection x -> -x mod 26!).
    # We still compute all 6 explicitly to be 100% transparent.

    # Accumulators for:
    #   1) Single random 24-char keystream
    #   2) Coupled 6 modes (random 24-char CT tested across all 6 modes on K4's exact cribs)
    #   3) Independent 6 modes (6 i.i.d. random 24-char keystreams — conservative upper bound)
    metrics = ("uniq", "triple_seg", "triple_all", "maxf", "ioc", "arc", "joint3")
    cnt_single = {k: 0 for k in metrics}
    cnt_coupled6 = {k: 0 for k in metrics}
    cnt_indep6 = {k: 0 for k in metrics}

    for _ in range(N_TRIALS // BATCH_SIZE):
        # --- Coupled 6 modes: draw random 24-char CT in STD (0..25) ---
        ct_std = rng.integers(0, 26, size=(BATCH_SIZE, 24), dtype=np.int16)
        ct_kry = std_to_kry[ct_std]

        ks_list = [
            (ct_std - std_pt) % 26,          # STD / vigenere
            (ct_std + std_pt) % 26,          # STD / beaufort
            (std_pt - ct_std) % 26,          # STD / variant
            (ct_kry - kry_pt) % 26,          # KRYPTOS / vigenere
            (ct_kry + kry_pt) % 26,          # KRYPTOS / beaufort
            (kry_pt - ct_kry) % 26,          # KRYPTOS / variant
        ]

        any_c = {k: np.zeros(BATCH_SIZE, dtype=np.bool_) for k in metrics}
        for idx_m, ks_arr in enumerate(ks_list):
            uniq, maxf, ioc, tseg, tall, arc = batch_keystream_metrics(ks_arr)
            h_uniq = uniq <= obs_uniq
            h_tseg = tseg
            h_tall = tall
            h_maxf = maxf >= obs_maxf
            h_ioc = ioc >= obs_ioc - 1e-12
            h_arc = arc <= obs_arc
            h_joint3 = h_uniq & h_tseg & h_maxf

            if idx_m == 1:  # STD/beaufort marginal = exact single random 24-char keystream
                cnt_single["uniq"] += int(np.sum(h_uniq))
                cnt_single["triple_seg"] += int(np.sum(h_tseg))
                cnt_single["triple_all"] += int(np.sum(h_tall))
                cnt_single["maxf"] += int(np.sum(h_maxf))
                cnt_single["ioc"] += int(np.sum(h_ioc))
                cnt_single["arc"] += int(np.sum(h_arc))
                cnt_single["joint3"] += int(np.sum(h_joint3))

            any_c["uniq"] |= h_uniq
            any_c["triple_seg"] |= h_tseg
            any_c["triple_all"] |= h_tall
            any_c["maxf"] |= h_maxf
            any_c["ioc"] |= h_ioc
            any_c["arc"] |= h_arc
            any_c["joint3"] |= h_joint3

        for k in metrics:
            cnt_coupled6[k] += int(np.sum(any_c[k]))

        # --- Independent 6 modes: 6 i.i.d. random 24-char keystreams ---
        any_i = {k: np.zeros(BATCH_SIZE, dtype=np.bool_) for k in metrics}
        for _m in range(6):
            rand_ks = rng.integers(0, 26, size=(BATCH_SIZE, 24), dtype=np.uint8)
            uniq, maxf, ioc, tseg, tall, arc = batch_keystream_metrics(rand_ks)
            h_uniq = uniq <= obs_uniq
            h_tseg = tseg
            h_tall = tall
            h_maxf = maxf >= obs_maxf
            h_ioc = ioc >= obs_ioc - 1e-12
            h_arc = arc <= obs_arc
            h_joint3 = h_uniq & h_tseg & h_maxf

            any_i["uniq"] |= h_uniq
            any_i["triple_seg"] |= h_tseg
            any_i["triple_all"] |= h_tall
            any_i["maxf"] |= h_maxf
            any_i["ioc"] |= h_ioc
            any_i["arc"] |= h_arc
            any_i["joint3"] |= h_joint3

        for k in metrics:
            cnt_indep6[k] += int(np.sum(any_i[k]))

    print(f"Monte Carlo ({N_TRIALS:,} trials) — Single Mode vs Look-Elsewhere (6 Modes):")
    print("  Note: Coupled-6 simulates random 24-char CT across all 6 modes on K4's actual cribs")
    print("        (capturing exact Vigenere/Variant symmetry & STD/KRYPTOS coupling);")
    print("        Indep-6 simulates 6 independent 24-char keystreams (upper bound).")
    print()
    print(f"  {'Metric':<34} {'Single p':>10} {'Coupled-6 p':>12} {'Indep-6 p':>11}")
    print("  " + "-" * 72)

    rows_to_print = [
        ("unique_letters <= 12", "uniq"),
        ("triple consecutive (20 seg pos)", "triple_seg"),
        ("triple consecutive (22 cat pos)", "triple_all"),
        ("max_letter_freq >= 5", "maxf"),
        (f"IoC >= {obs_ioc:.5f}", "ioc"),
        ("JOINT (uniq<=12 & trip & maxf>=5)", "joint3"),
        ("circular arc length <= 20 / 26", "arc"),
    ]
    out_probs: dict[str, float] = {}
    for desc, key in rows_to_print:
        p1 = cnt_single[key] / N_TRIALS
        pc = cnt_coupled6[key] / N_TRIALS
        pi = cnt_indep6[key] / N_TRIALS
        out_probs[f"{key}_single"] = p1
        out_probs[f"{key}_coupled6"] = pc
        out_probs[f"{key}_indep6"] = pi
        print(f"  {desc:<34} {p1:10.5f} {pc:12.5f} {pi:11.5f}")
    print()

    # =========================================================================
    # PART C: Structural Follow-Up on STD/Beaufort Keystream
    # =========================================================================
    print("=" * 78)
    print("PART C: STRUCTURAL FOLLOW-UP ON STD/BEAUFORT 24-CHAR KEYSTREAM")
    print("=" * 78)
    ks = obs_std_beau["ks"]
    shifts = obs_std_beau["shifts"]
    freq = Counter(ks)
    present_sorted = sorted(set(shifts))
    missing_sorted = [i for i in range(26) if i not in freq_keys(shifts)]

    print(f"Keystream (24 chars) : {obs_std_beau['ks1']} | {obs_std_beau['ks2']}")
    print(f"Shifts (A=0..Z=25)   : {shifts}")
    print(f"Sorted unique shifts : {present_sorted}  (min={min(shifts)} '{STD_ALPHABET[min(shifts)]}', max={max(shifts)} '{STD_ALPHABET[max(shifts)]}')")
    print(f"Missing shifts (14)  : {missing_sorted}")
    print(f"Missing letters      : {''.join(STD_ALPHABET[i] for i in missing_sorted)}")
    print(f"Letter frequencies   : " + ", ".join(f"{ch}:{c}" for ch, c in sorted(freq.items(), key=lambda x: (-x[1], x[0]))))
    print(f"Keystream IoC        : {obs_ioc:.6f}  (Random: 0.038462, English: ~0.0667)")
    print(f"English chi-squared  : {chi_squared_english(ks):.2f}  (lower is more English-like; typical 24-char English ~15-35)")
    print(f"English monogram LL  : {monogram_log_likelihood(ks):.3f} per char  (English ~ -2.85, Random ~ -3.26)")
    print()

    # Exact circular arc probability
    exact_arc_20 = exact_circular_arc_prob(n=24, m=26, arc_len=20)
    mc_arc_20 = out_probs["arc_single"]
    # Also exact probability of specifically landing in [1..20] (fixed window, no circular freedom)
    fixed_window_20 = (20 / 26) ** 24
    print("Circular Arc Analysis (all 24 shifts inside contiguous 20-value arc [1..20] of Z_26):")
    print(f"  Exact P(all 24 in SOME contiguous 20-arc of Z_26) : {exact_arc_20:.6f}  (1 in {1.0 / exact_arc_20:.1f})")
    print(f"  Monte Carlo verification (single mode, 100k)      : {mc_arc_20:.6f}")
    print(f"  Look-elsewhere Coupled-6 P(arc <= 20)             : {out_probs['arc_coupled6']:.6f}  (1 in {1.0 / max(out_probs['arc_coupled6'], 1e-9):.1f})")
    print(f"  Look-elsewhere Indep-6   P(arc <= 20)             : {out_probs['arc_indep6']:.6f}  (1 in {1.0 / max(out_probs['arc_indep6'], 1e-9):.1f})")
    print(f"  (For reference, fixed window [1..20] only: (20/26)^24 = {fixed_window_20:.6f})")
    print()
    return out_probs


def freq_keys(shifts: list[int]) -> set[int]:
    return set(shifts)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    res_a = run_part_a(rng)
    res_bc = run_part_b_and_c(rng)

    elapsed = time.perf_counter() - t0
    print("=" * 78)
    print("SUMMARY VERDICT (Significance threshold: p < 0.01 after look-elsewhere correction)")
    print("=" * 78)
    print(
        f"A. Lag-7 Autocorrelation (9/90, 2.60x): "
        f"LEE-48 p = {res_a['K4_Multiset_Shuffle_p_lee_matches']:.4f} (K4 multiset) / "
        f"{res_a['Uniform_Random_97_p_lee_matches']:.4f} (uniform)"
    )
    print(
        f"B. STD/Beaufort Keystream (6-mode coupled LEE):"
    )
    print(f"   - unique <= 12            : p = {res_bc['uniq_coupled6']:.4f}")
    print(f"   - triple consecutive (KKK): p = {res_bc['triple_seg_coupled6']:.4f}")
    print(f"   - max_freq >= 5 (K x 5)   : p = {res_bc['maxf_coupled6']:.4f}")
    print(f"   - IoC >= observed         : p = {res_bc['ioc_coupled6']:.4f}")
    print(f"   - JOINT (uniq&trip&maxf)  : p = {res_bc['joint3_coupled6']:.4f}")
    print(f"C. STD/Beaufort Arc <= 20/26 : p = {res_bc['arc_coupled6']:.4f} (single exact = {exact_circular_arc_prob(24, 26, 20):.4f})")
    print(f"\nElapsed time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
