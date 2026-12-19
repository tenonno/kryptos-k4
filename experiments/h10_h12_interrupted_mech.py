"""Experiments H10 & H12 for Kryptos K4.

H10 — Interrupted Key, Multi-Indicator Quagmire & Running Key from K1/K2/K3:
  1. Recover 24-char crib keystreams across all 6 modes (STD/KRYPTOS x Vig/Beau/Var).
  2. Check for interrupted-key resets:
     - Model-free repeated substrings (len >= 3) within/across the two crib keystreams.
     - Thematic keyword prefix/substring scans & bounded-reset interrupted-key DP.
     - Multi-indicator Quagmire (2-block indicator shift between crib 1 and crib 2, p=1..16).
  3. Test running-key decryption using K1, K2, K3 plaintexts & ciphertexts (all offsets
     0..len-97) across all 6 modes.

H12 — M-138-A Strip Cipher & Hagelin M-209 Wheel-Sum Keystream:
  1. M-138-A (N = 10..30 strips):
     - Exact bijection consistency per residue class i % N.
     - Strict M-138-A no-fixed-point check (offset != 0 on all strips).
     - Relaxed M-138-A per-strip offset check (offset == 0 implies all chars on strip are fixed).
     - Periodic IoC for N = 10..30.
  2. Hagelin M-209 (6 wheels: 26, 25, 23, 21, 19, 17):
     - Beaufort shift distribution (STD & KRYPTOS; K=(C+P)%26 and M-209 K=(C+P+1)%26).
     - Wheel-lag correlation & Monte Carlo comparison against genuine M-209 keystreams.
     - Exact CSP backtracking solver for 6-wheel binary pin-state decomposition across
       canonical M-209 lug sets, plus random-target null-hypothesis baseline.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import permutations
import math
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    periodic_ioc,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.k123 import (
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)

ALPHABETS: list[tuple[str, str]] = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
]
MODES: list[str] = ["vigenere", "beaufort", "variant"]
CRIB_POSITIONS: list[int] = sorted(CRIB_CHARS.keys())
TOTAL_CRIBS: int = len(CRIB_POSITIONS)

THEMATIC_KEYWORDS: list[str] = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLIN",
    "CLOCK",
    "EAST",
    "NORTHEAST",
    "EASTNORTHEAST",
    "BERLINCLOCK",
    "SHADOW",
    "LANGLEY",
    "SANBORN",
    "SCHEIDT",
    "WEBSTER",
    "CARTER",
    "EGYPT",
    "ILLUSION",
    "IQLUSION",
    "INVISIBLE",
    "MAGNETIC",
    "UNDERGROUND",
    "UNDERGRUUND",
    "LOCATION",
    "UNKNOWN",
    "SLOWLY",
    "DESPARATLY",
    "PASSAGE",
    "CHAMBER",
    "CANDLE",
    "LIGHT",
    "SHADING",
    "NUANCE",
    "ABSENCE",
    "ENIGMA",
    "CIPHER",
    "SCULPTURE",
    "LAYERTWO",
    "IDBYROWS",
    "VIRGINIA",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "COMPASS",
    "LODESTONE",
]


def build_variants() -> list[dict]:
    variants = []
    for alpha_name, alpha in ALPHABETS:
        idx = {ch: i for i, ch in enumerate(alpha)}
        for mode in MODES:
            ks_slices: dict[int, str] = {}
            req_key: dict[int, int] = {}
            for start, word in CRIBS.items():
                ct_slice = K4_CIPHERTEXT[start : start + len(word)]
                ks = recover_key_stream(ct_slice, word, alphabet=alpha, mode=mode)
                ks_slices[start] = ks
                for offset, ch in enumerate(ks):
                    req_key[start + offset] = idx[ch]
            variants.append(
                {
                    "name": f"{alpha_name}/{mode}",
                    "alpha_name": alpha_name,
                    "alpha": alpha,
                    "mode": mode,
                    "idx": idx,
                    "ks1": ks_slices[21],
                    "ks2": ks_slices[63],
                    "ks_all": ks_slices[21] + ks_slices[63],
                    "req_key": req_key,
                }
            )
    return variants


# ===========================================================================
# H10: Interrupted Key, Multi-Indicator Quagmire & Running Key from K1/K2/K3
# ===========================================================================

def find_repeated_substrings(s1: str, s2: str, min_len: int = 3) -> list[tuple[str, list[tuple[str, int]]]]:
    """Find all substrings of length >= min_len appearing >= 2 times across (s1, s2)."""
    hits: list[tuple[str, list[tuple[str, int]]]] = []
    max_len = max(len(s1), len(s2))
    for L in range(min_len, max_len + 1):
        occ: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for label, s in (("ks1", s1), ("ks2", s2)):
            for i in range(len(s) - L + 1):
                occ[s[i : i + L]].append((label, i))
        for sub, locs in sorted(occ.items()):
            if len(locs) >= 2:
                hits.append((sub, locs))
    return hits


def interrupted_key_dp(target: str, keyword: str, min_seg: int = 3) -> int:
    """Max matching chars in `target` using `keyword` with resets to index 0.

    - First segment may start at any offset in `keyword` (since crib starts mid-message).
    - Every subsequent segment resets to keyword[0] and must have length >= min_seg
      (except possibly the final truncated segment at the end of the crib, which must
      still be >= 1, while every completed segment before a reset has length >= min_seg).
    """
    n = len(target)
    m = len(keyword)
    # dp[i] = max matches for target[0:i] ending right before a reset at i
    neg_inf = -10**9
    dp = [neg_inf] * (n + 1)
    dp[0] = 0

    # First segment: starts at any offset s in 0..m-1, length L >= 1 (if L < n, requires L >= min_seg)
    for end in range(1, n + 1):
        if end < n and end < min_seg:
            continue
        best_first = neg_inf
        for s in range(m):
            score = sum(
                1 for k in range(end) if target[k] == keyword[(s + k) % m]
            )
            if score > best_first:
                best_first = score
        if best_first > dp[end]:
            dp[end] = best_first

    # Subsequent segments: reset to index 0 of keyword
    for start in range(min_seg, n):
        if dp[start] <= neg_inf // 2:
            continue
        score = 0
        for end in range(start + 1, n + 1):
            k = end - 1 - start
            if target[end - 1] == keyword[k % m]:
                score += 1
            seg_len = end - start
            if end == n or seg_len >= min_seg:
                cand = dp[start] + score
                if cand > dp[end]:
                    dp[end] = cand

    return dp[n]


def run_h10(variants: list[dict]) -> dict:
    print("=" * 78)
    print("EXPERIMENT H10: INTERRUPTED KEY, MULTI-INDICATOR QUAGMIRE & K1/K2/K3 RUNNING KEY")
    print("=" * 78)

    # 1. Print recovered crib keystreams and check repeated substrings
    print("\n[H10.1] Recovered Crib Keystreams & Model-Free Repeated Substrings (len >= 3)")
    print("-" * 78)
    rep3_total = 0
    ks_iocs = {}
    for v in variants:
        ioc_ks = index_of_coincidence(v["ks_all"])
        ks_iocs[v["name"]] = ioc_ks
        reps3 = find_repeated_substrings(v["ks1"], v["ks2"], min_len=3)
        reps2 = find_repeated_substrings(v["ks1"], v["ks2"], min_len=2)
        reps2_only = [r for r in reps2 if len(r[0]) == 2]
        rep3_total += len(reps3)
        print(
            f"  {v['name']:16s} | ks1={v['ks1']} | ks2={v['ks2']} | "
            f"ks_IoC={ioc_ks:.5f} | rep(>=3)={len(reps3)}, rep(==2)={len(reps2_only)}"
        )
        for sub, locs in reps3:
            print(f"      -> repeated len>=3: '{sub}' at {locs}")

    # 2. Thematic keyword prefix/substring scan & interrupted-key DP
    print("\n[H10.2] Thematic Keyword Prefix/Substring Scan & Interrupted-Key DP (min_seg=3)")
    print("-" * 78)
    prefix3_hits = []
    sub3_hits = []
    best_dp = (-1, "", "")  # (matches/24, variant, keyword)
    best_dp_seg4 = (-1, "", "")

    for v in variants:
        ks1, ks2 = v["ks1"], v["ks2"]
        for kw in THEMATIC_KEYWORDS:
            # Check prefix of length >= 3
            if len(kw) >= 3:
                pref3 = kw[:3]
                for label, s in (("ks1", ks1), ("ks2", ks2)):
                    pos = s.find(pref3)
                    if pos != -1:
                        # extend match length
                        mlen = 3
                        while (
                            pos + mlen < len(s)
                            and mlen < len(kw)
                            and s[pos + mlen] == kw[mlen]
                        ):
                            mlen += 1
                        prefix3_hits.append((mlen, v["name"], kw, label, pos, s[pos : pos + mlen]))
                # Check any length-3 substring of kw
                for i in range(len(kw) - 2):
                    sub = kw[i : i + 3]
                    for label, s in (("ks1", ks1), ("ks2", ks2)):
                        if sub in s:
                            sub3_hits.append((v["name"], kw, sub, label))

            sc3 = interrupted_key_dp(ks1, kw, min_seg=3) + interrupted_key_dp(ks2, kw, min_seg=3)
            if sc3 > best_dp[0]:
                best_dp = (sc3, v["name"], kw)
            sc4 = interrupted_key_dp(ks1, kw, min_seg=4) + interrupted_key_dp(ks2, kw, min_seg=4)
            if sc4 > best_dp_seg4[0]:
                best_dp_seg4 = (sc4, v["name"], kw)

    prefix3_hits.sort(key=lambda x: -x[0])
    print(f"  Keywords tested                    : {len(THEMATIC_KEYWORDS)}")
    print(f"  Exact keyword prefix (len>=3) hits : {len(prefix3_hits)}")
    for mlen, vname, kw, label, pos, matched in prefix3_hits[:10]:
        print(f"    len={mlen} | {vname:16s} | kw={kw:14s} | {label}[{pos}:] = '{matched}'")
    print(f"  Any len-3 keyword substring hits   : {len(sub3_hits)} (expected by chance ~ {6 * len(THEMATIC_KEYWORDS) * 6 * 20 / 26**3:.1f})")
    print(
        f"  Interrupted-Key DP best (min_seg=3): {best_dp[0]}/24 ({best_dp[1]}, kw={best_dp[2]})"
    )
    print(
        f"  Interrupted-Key DP best (min_seg=4): {best_dp_seg4[0]}/24 ({best_dp_seg4[1]}, kw={best_dp_seg4[2]})"
    )

    # 3. Multi-Indicator Quagmire (2-block indicator shift between crib 1 & crib 2)
    print("\n[H10.3] Multi-Indicator Quagmire (2-block indicator shift, p = 1..16)")
    print("-" * 78)
    multi_ind_hits24 = []
    multi_ind_best_le12 = (-1, "", 0, 0)
    for p in range(1, 17):
        best_p = (-1, "", 0)
        for v in variants:
            rk = v["req_key"]
            for delta in range(26):
                buckets: dict[int, list[int]] = defaultdict(list)
                for pos in CRIB_POSITIONS:
                    val = rk[pos] if pos < 50 else (rk[pos] - delta) % 26
                    buckets[pos % p].append(val)
                matches = sum(Counter(vals).most_common(1)[0][1] for vals in buckets.values())
                if matches > best_p[0]:
                    best_p = (matches, v["name"], delta)
                if matches == 24:
                    multi_ind_hits24.append((p, v["name"], delta))
        if p <= 12 and best_p[0] > multi_ind_best_le12[0]:
            multi_ind_best_le12 = (best_p[0], best_p[1], p, best_p[2])
        if p <= 12 or best_p[0] == 24:
            print(f"  p={p:2d}: best={best_p[0]:2d}/24 ({best_p[1]:16s}, delta={best_p[2]:2d})")
    print(f"  Total 24/24 hits (p=1..16): {len(multi_ind_hits24)}")
    if multi_ind_hits24:
        for p, vname, d in multi_ind_hits24[:10]:
            print(f"    -> p={p:2d}, {vname}, delta={d}")

    # 4. Running Key from K1, K2, K3 plaintexts & ciphertexts
    print("\n[H10.4] Running Key Using K1, K2, K3 Plaintexts & Ciphertexts (all offsets 0..len-97)")
    print("-" * 78)
    k1_pt = decrypt_k1()
    k1_ct = K1_CIPHERTEXT
    k2_pt = decrypt_k2()
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k3_data = decrypt_k3_steps()
    k3_pt = k3_data["plaintext"]
    k3_ct = k3_data["ciphertext"]

    sources: list[tuple[str, str]] = [
        ("K1_PT_x2", k1_pt + k1_pt),
        ("K1_CT_x2", k1_ct + k1_ct),
        ("K2_PT", k2_pt),
        ("K2_CT", k2_ct),
        ("K3_PT", k3_pt),
        ("K3_CT", k3_ct),
        ("K123_PT", k1_pt + k2_pt + k3_pt),
        ("K123_CT", k1_ct + k2_ct + k3_ct),
    ]

    decrypt_fn = {
        "vigenere": vigenere_decrypt,
        "beaufort": beaufort_decrypt,
        "variant": variant_beaufort_decrypt,
    }

    rk_best_crib = (-1, 0.0, "", 0, "", "")  # (crib, ioc, src, off, mode, pt)
    rk_best_ioc = (0.0, -1, "", 0, "", "")   # (ioc, crib, src, off, mode, pt)
    total_trials = 0
    per_source_best = {}

    for src_name, src_text in sources:
        max_off = len(src_text) - len(K4_CIPHERTEXT)
        src_best = (-1, 0.0, 0, "")
        for off in range(max_off + 1):
            key_slice = src_text[off : off + len(K4_CIPHERTEXT)]
            for alpha_name, alpha in ALPHABETS:
                for mode in MODES:
                    total_trials += 1
                    pt = decrypt_fn[mode](K4_CIPHERTEXT, key_slice, alphabet=alpha)
                    m, _ = check_cribs(pt)
                    ioc = index_of_coincidence(pt)
                    mode_tag = f"{alpha_name}/{mode}"
                    if (m, ioc) > (src_best[0], src_best[1]):
                        src_best = (m, ioc, off, mode_tag)
                    if (m, ioc) > (rk_best_crib[0], rk_best_crib[1]):
                        rk_best_crib = (m, ioc, src_name, off, mode_tag, pt)
                    if (ioc, m) > (rk_best_ioc[0], rk_best_ioc[1]):
                        rk_best_ioc = (ioc, m, src_name, off, mode_tag, pt)
        per_source_best[src_name] = (len(src_text), max_off + 1, src_best)
        print(
            f"  {src_name:10s} (len={len(src_text):3d}, offsets={max_off + 1:3d}): "
            f"best_crib={src_best[0]:2d}/24 (IoC={src_best[1]:.5f}, off={src_best[2]:3d}, {src_best[3]})"
        )

    print(f"\n  Total running-key trials : {total_trials:,}")
    print(
        f"  Overall best crib match  : {rk_best_crib[0]}/24 | IoC={rk_best_crib[1]:.5f} | "
        f"{rk_best_crib[2]}[off={rk_best_crib[3]}] ({rk_best_crib[4]})"
    )
    print(f"    preview: {rk_best_crib[5][:60]}...")
    print(
        f"  Overall best plaintext IoC: {rk_best_ioc[0]:.5f} | crib={rk_best_ioc[1]}/24 | "
        f"{rk_best_ioc[2]}[off={rk_best_ioc[3]}] ({rk_best_ioc[4]})"
    )

    return {
        "rep3_total": rep3_total,
        "ks_iocs": ks_iocs,
        "prefix3_hits": prefix3_hits,
        "best_dp": best_dp,
        "best_dp_seg4": best_dp_seg4,
        "multi_ind_hits24": multi_ind_hits24,
        "multi_ind_best_le12": multi_ind_best_le12,
        "rk_best_crib": rk_best_crib,
        "rk_best_ioc": rk_best_ioc,
        "total_trials": total_trials,
    }


# ===========================================================================
# H12: M-138-A Strip Cipher & Hagelin M-209 Wheel-Sum Keystream
# ===========================================================================

def max_bijection_matches(pairs: list[tuple[str, str]]) -> int:
    """Maximum number of (P, C) pairs in a residue class consistent with a bijection."""
    # Exact small-group solver: group size among 24 cribs for N >= 10 is at most 3!
    n = len(pairs)
    best = 0
    for mask in range(1, 1 << n):
        p_to_c: dict[str, str] = {}
        c_to_p: dict[str, str] = {}
        ok = True
        cnt = 0
        for i in range(n):
            if (mask >> i) & 1:
                p, c = pairs[i]
                if p in p_to_c and p_to_c[p] != c:
                    ok = False
                    break
                if c in c_to_p and c_to_p[c] != p:
                    ok = False
                    break
                p_to_c[p] = c
                c_to_p[c] = p
                cnt += 1
        if ok and cnt > best:
            best = cnt
    return best


def max_m138a_strip_matches(pairs: list[tuple[str, str]], allow_zero_offset: bool) -> int:
    """Max matches for one M-138-A strip.

    - If offset != 0: bijection with NO fixed points (p != c for every kept pair).
    - If offset == 0 (only when allow_zero_offset=True): identity map (p == c for every kept pair).
    """
    nonzero_pairs = [(p, c) for p, c in pairs if p != c]
    best_nonzero = max_bijection_matches(nonzero_pairs) if nonzero_pairs else 0
    if not allow_zero_offset:
        return best_nonzero
    best_zero = sum(1 for p, c in pairs if p == c)
    return max(best_nonzero, best_zero)


def run_h12_m138a() -> dict:
    print("\n" + "=" * 78)
    print("EXPERIMENT H12.1: M-138-A STRIP CIPHER (N = 10..30 STRIPS)")
    print("=" * 78)

    fixed_points = [
        (pos, CRIB_CHARS[pos], K4_CIPHERTEXT[pos])
        for pos in CRIB_POSITIONS
        if CRIB_CHARS[pos] == K4_CIPHERTEXT[pos]
    ]
    print(f"  K4 crib fixed points (P == C): {fixed_points}")
    print(
        "  (In standard M-138-A with strip offset != 0, fixed points are impossible;\n"
        "   if offset == 0 on a strip, EVERY character on that strip must satisfy P == C.)\n"
    )

    print(
        f"  {'N':>2s} | {'IoC':>7s} | {'Bijection':>9s} | {'Strict(d!=0)':>12s} | "
        f"{'PerStrip(d>=0)':>14s} | {'Conflicts / Notes'}"
    )
    print("  " + "-" * 74)

    surviving_bijection = []
    surviving_strict = []
    surviving_perstrip = []
    rows = []

    for N in range(10, 31):
        buckets: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
        for pos in CRIB_POSITIONS:
            buckets[pos % N].append((pos, CRIB_CHARS[pos], K4_CIPHERTEXT[pos]))

        bij_score = 0
        strict_score = 0
        perstrip_score = 0
        bij_conflicts = []
        fp_conflicts = []

        for r, items in sorted(buckets.items()):
            pairs = [(p, c) for _, p, c in items]
            b_sc = max_bijection_matches(pairs)
            s_sc = max_m138a_strip_matches(pairs, allow_zero_offset=False)
            p_sc = max_m138a_strip_matches(pairs, allow_zero_offset=True)
            bij_score += b_sc
            strict_score += s_sc
            perstrip_score += p_sc

            if b_sc < len(items):
                bij_conflicts.append(f"r={r}({[(pos, p + '->' + c) for pos, p, c in items]})")
            if p_sc < len(items) and b_sc == len(items):
                fp_conflicts.append(f"r={r}(mix FP+nonFP)")

        ioc_n = periodic_ioc(K4_CIPHERTEXT, N)
        if bij_score == 24:
            surviving_bijection.append((N, ioc_n))
        if strict_score == 24:
            surviving_strict.append((N, ioc_n))
        if perstrip_score == 24:
            surviving_perstrip.append((N, ioc_n))

        notes = []
        if bij_conflicts:
            notes.append(f"bij:{len(bij_conflicts)}")
        if fp_conflicts:
            notes.append(" ".join(fp_conflicts))
        if bij_score == 24 and perstrip_score == 24:
            notes.append("SURVIVES per-strip(d>=0)")
        elif bij_score == 24:
            notes.append("bijection OK, d=0 conflict")

        rows.append((N, ioc_n, bij_score, strict_score, perstrip_score))
        print(
            f"  {N:2d} | {ioc_n:7.5f} | {bij_score:2d}/24     | {strict_score:2d}/24        | "
            f"{perstrip_score:2d}/24          | {', '.join(notes)}"
        )

    print()
    print(f"  Surviving strict M-138-A (d != 0, 24/24)      : {[n for n, _ in surviving_strict]}")
    print(f"  Surviving per-strip M-138-A (d in 0..25, 24/24): {[n for n, _ in surviving_perstrip]}")
    print(f"  Surviving general bijection (24/24)           : {[n for n, _ in surviving_bijection]}")
    if surviving_perstrip:
        best_n, best_ioc = max(surviving_perstrip, key=lambda x: x[1])
        print(f"  Max periodic IoC among per-strip survivors    : {best_ioc:.5f} (at N={best_n})")
    max_all_ioc = max(rows, key=lambda x: x[1])
    print(f"  Max periodic IoC across N=10..30              : {max_all_ioc[1]:.5f} (at N={max_all_ioc[0]})")

    return {
        "fixed_points": fixed_points,
        "surviving_bijection": surviving_bijection,
        "surviving_strict": surviving_strict,
        "surviving_perstrip": surviving_perstrip,
        "rows": rows,
    }


# ===========================================================================
# H12.2: Hagelin M-209 Wheel-Sum Keystream
# ===========================================================================

M209_WHEELS: tuple[int, ...] = (26, 25, 23, 21, 19, 17)

CANONICAL_LUG_SETS: list[tuple[str, tuple[int, ...]]] = [
    ("classic_1_1_2_4_8_11 (sum=27)", (1, 1, 2, 4, 8, 11)),
    ("classic_11_8_4_2_1_1 (rev)", (11, 8, 4, 2, 1, 1)),
    ("classic_1_2_3_5_6_10 (sum=27)", (1, 2, 3, 5, 6, 10)),
    ("classic_1_2_4_5_7_8  (sum=27)", (1, 2, 4, 5, 7, 8)),
    ("classic_1_1_2_3_7_13 (sum=27)", (1, 1, 2, 3, 7, 13)),
    ("classic_1_2_3_4_7_10 (sum=27)", (1, 2, 3, 4, 7, 10)),
    ("lug_1_2_3_4_6_9      (sum=25)", (1, 2, 3, 4, 6, 9)),
    ("lug_1_1_2_4_6_10     (sum=24)", (1, 1, 2, 4, 6, 10)),
    ("lug_1_2_2_4_5_8      (sum=22)", (1, 2, 2, 4, 5, 8)),
    ("lug_1_1_2_3_5_8      (sum=20)", (1, 1, 2, 3, 5, 8)),
    ("equal_4_4_4_5_5_5    (sum=27)", (4, 4, 4, 5, 5, 5)),
]


def circular_dist26(a: int, b: int) -> int:
    d = abs(a - b) % 26
    return min(d, 26 - d)


def wheel_lag_stats(shifts: dict[int, int]) -> dict[int, tuple[int, float, int]]:
    """For each M-209 wheel period L, compute shared crib pairs, mean circular diff, exact matches."""
    out = {}
    for L in M209_WHEELS:
        pairs = [
            (i, j)
            for idx_i, i in enumerate(CRIB_POSITIONS)
            for j in CRIB_POSITIONS[idx_i + 1 :]
            if i % L == j % L
        ]
        if pairs:
            mean_d = sum(circular_dist26(shifts[i], shifts[j]) for i, j in pairs) / len(pairs)
            exact = sum(1 for i, j in pairs if shifts[i] == shifts[j])
        else:
            mean_d, exact = 0.0, 0
        out[L] = (len(pairs), mean_d, exact)
    return out


def solve_m209_csp(
    target_shifts: dict[int, int],
    lugs: tuple[int, ...],
    node_limit: int = 50000,
) -> tuple[str, int, dict[tuple[int, int], int] | None]:
    """Exact backtracking CSP solver with dynamic MRV + forward checking.

    Returns (status in {'SAT', 'UNSAT', 'TIMEOUT'}, nodes_visited, pin_assignment_or_None).
    """
    patterns_by_val: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for mask in range(64):
        bits = tuple((mask >> w) & 1 for w in range(6))
        val = sum(lugs[w] * bits[w] for w in range(6)) % 26
        patterns_by_val[val].append(bits)

    for pos in CRIB_POSITIONS:
        if not patterns_by_val[target_shifts[pos]]:
            return ("UNSAT", 0, None)

    pos_keys: dict[int, list[tuple[int, int]]] = {
        pos: [(w, pos % M209_WHEELS[w]) for w in range(6)]
        for pos in CRIB_POSITIONS
    }
    pos_patterns: dict[int, list[tuple[int, ...]]] = {
        pos: patterns_by_val[target_shifts[pos]] for pos in CRIB_POSITIONS
    }

    assigned: dict[tuple[int, int], int] = {}
    used_pos: set[int] = set()
    nodes = 0
    timed_out = False

    def compatible_patterns(pos: int) -> list[tuple[int, ...]]:
        keys = pos_keys[pos]
        out = []
        for bits in pos_patterns[pos]:
            ok = True
            for w in range(6):
                k = keys[w]
                if k in assigned and assigned[k] != bits[w]:
                    ok = False
                    break
            if ok:
                out.append(bits)
        return out

    def backtrack() -> bool:
        nonlocal nodes, timed_out
        if len(used_pos) == len(CRIB_POSITIONS):
            return True
        nodes += 1
        if nodes > node_limit:
            timed_out = True
            return False

        # Dynamic MRV + forward checking: pick unassigned pos with fewest compatible patterns
        best_pos = -1
        best_cands: list[tuple[int, ...]] | None = None
        for pos in CRIB_POSITIONS:
            if pos in used_pos:
                continue
            cands = compatible_patterns(pos)
            if not cands:
                return False  # Forward-checking wipeout
            if best_cands is None or len(cands) < len(best_cands):
                best_cands = cands
                best_pos = pos
                if len(best_cands) == 1:
                    break

        assert best_cands is not None
        used_pos.add(best_pos)
        keys = pos_keys[best_pos]
        for bits in best_cands:
            newly_set = []
            for w in range(6):
                k = keys[w]
                if k not in assigned:
                    assigned[k] = bits[w]
                    newly_set.append(k)
            if backtrack():
                return True
            for k in newly_set:
                del assigned[k]
            if timed_out:
                break
        used_pos.remove(best_pos)
        return False

    sat = backtrack()
    if sat:
        return ("SAT", nodes, dict(assigned))
    return ("TIMEOUT" if timed_out else "UNSAT", nodes, None)


def run_h12_m209() -> dict:
    print("\n" + "=" * 78)
    print("EXPERIMENT H12.2: HAGELIN M-209 WHEEL-SUM KEYSTREAM (26, 25, 23, 21, 19, 17)")
    print("=" * 78)

    # Count unique pins touched by the 24 crib positions
    unique_pins = [len({pos % L for pos in CRIB_POSITIONS}) for L in M209_WHEELS]
    total_pins = sum(M209_WHEELS)
    touched_pins = sum(unique_pins)
    print(f"  Wheel lengths         : {M209_WHEELS} (total pins = {total_pins})")
    bits_needed = 24 * math.log2(26)
    print(
        f"  Unique pins in cribs  : {tuple(unique_pins)} (total = {touched_pins} binary vars "
        f"vs 24*log2(26) = {bits_needed:.2f} constraint bits -> OVERDETERMINED by "
        f"{bits_needed - touched_pins:.2f} bits!)"
    )

    print("\n  K4 ciphertext periodic IoC at M-209 wheel periods:")
    wheel_iocs = {L: periodic_ioc(K4_CIPHERTEXT, L) for L in M209_WHEELS}
    print(
        "   ",
        " | ".join(f"L={L}: {wheel_iocs[L]:.5f}" for L in M209_WHEELS),
    )

    # Build the 4 Beaufort shift targets: STD/KRYPTOS x {K=(C+P)%26, M209 K=(C+P+1)%26}
    targets: list[tuple[str, dict[int, int]]] = []
    for alpha_name, alpha in ALPHABETS:
        idx = {ch: i for i, ch in enumerate(alpha)}
        for label, offset in (("Beaufort K=(C+P)%26", 0), ("M209 K=(C+P+1)%26", 1)):
            shifts = {
                pos: (idx[K4_CIPHERTEXT[pos]] + idx[CRIB_CHARS[pos]] + offset) % 26
                for pos in CRIB_POSITIONS
            }
            targets.append((f"{alpha_name} {label}", shifts))

    # 1. Shift distribution & wheel-lag correlation
    print("\n[H12.2a] Shift Distribution & Shared-Wheel Correlation (vs Monte Carlo M-209)")
    print("-" * 78)

    rng = random.Random(42)
    # Monte Carlo baseline: 2000 genuine M-209 keystreams with classic (1,1,2,4,8,11) & 50% active pins
    mc_lugs = (1, 1, 2, 4, 8, 11)
    mc_iocs = []
    mc_distinct = []
    mc_lag_means: dict[int, list[float]] = {L: [] for L in M209_WHEELS}
    for _ in range(2000):
        pins = [[rng.randint(0, 1) for _ in range(L)] for L in M209_WHEELS]
        ks = {
            pos: sum(mc_lugs[w] * pins[w][pos % M209_WHEELS[w]] for w in range(6)) % 26
            for pos in CRIB_POSITIONS
        }
        vals = list(ks.values())
        cnt = Counter(vals)
        ioc_v = sum(c * (c - 1) for c in cnt.values()) / (24 * 23)
        mc_iocs.append(ioc_v)
        mc_distinct.append(len(cnt))
        wstats = wheel_lag_stats(ks)
        for L in M209_WHEELS:
            mc_lag_means[L].append(wstats[L][1])

    # Also Uniform random baseline (expected circular distance on Z_26 = 6.50)
    print(
        f"  Monte Carlo M-209 (1,1,2,4,8,11, N=2000): "
        f"mean_shift_IoC={statistics.mean(mc_iocs):.5f}, "
        f"mean_distinct={statistics.mean(mc_distinct):.2f}/26"
    )
    print(
        "  MC M-209 mean circular diff at shared wheel pairs: "
        + ", ".join(f"L={L}:{statistics.mean(mc_lag_means[L]):.2f}" for L in M209_WHEELS)
    )
    print("  (Uniform random expectation: IoC=0.03846, distinct=16.0/26, circular_diff=6.50)\n")

    dist_summary = {}
    for name, shifts in targets:
        vals = [shifts[p] for p in CRIB_POSITIONS]
        cnt = Counter(vals)
        shift_ioc = sum(c * (c - 1) for c in cnt.values()) / (24 * 23)
        sorted_u = sorted(cnt.keys())
        gaps = [
            (sorted_u[(i + 1) % len(sorted_u)] - sorted_u[i]) % 26
            for i in range(len(sorted_u))
        ]
        max_gap = max(gaps) if gaps else 26
        min_span = 26 - max_gap
        wstats = wheel_lag_stats(shifts)
        mean_all_shared = sum(wstats[L][0] * wstats[L][1] for L in M209_WHEELS) / sum(
            wstats[L][0] for L in M209_WHEELS
        )
        dist_summary[name] = (shift_ioc, len(cnt), min_span, mean_all_shared, wstats)
        print(f"  {name}:")
        print(f"    shifts   : {vals}")
        print(
            f"    distinct={len(cnt):2d}/26 | shift_IoC={shift_ioc:.5f} | "
            f"min_circular_span={min_span:2d} (max_gap={max_gap}) | "
            f"weighted_wheel_circ_diff={mean_all_shared:.2f}"
        )
        print(
            "    wheel diffs: "
            + ", ".join(
                f"L={L}({wstats[L][0]}p):{wstats[L][1]:.2f}" for L in M209_WHEELS
            )
        )

    # 2. Exact CSP decomposition across canonical lug sets + random null baseline
    print("\n[H12.2b] Exact 6-Wheel Binary Pin-State Decomposition (CSP) vs Random Null Baseline")
    print("-" * 78)
    print(f"  {'Lug Set':30s} | {'STD Beau':>8s} | {'STD M209':>8s} | {'KRY Beau':>8s} | {'KRY M209':>8s} | {'Random(50)'}")
    print("  " + "-" * 74)

    # Pre-generate 50 random 24-element targets
    rand_targets = [
        {pos: rng.randint(0, 25) for pos in CRIB_POSITIONS} for _ in range(50)
    ]

    csp_results = {}
    for lug_name, lugs in CANONICAL_LUG_SETS:
        res_flags = []
        for _, shifts in targets:
            status, nodes, _ = solve_m209_csp(shifts, lugs)
            res_flags.append(status)
        rand_sat = 0
        rand_to = 0
        for rt in rand_targets:
            st, _, _ = solve_m209_csp(rt, lugs)
            if st == "SAT":
                rand_sat += 1
            elif st == "TIMEOUT":
                rand_to += 1
        csp_results[lug_name] = (res_flags, rand_sat, rand_to)
        to_note = f" (TO:{rand_to})" if rand_to else ""
        print(
            f"  {lug_name:30s} | {res_flags[0]:>8s} | {res_flags[1]:>8s} | "
            f"{res_flags[2]:>8s} | {res_flags[3]:>8s} | {rand_sat:2d}/50 ({rand_sat*2:3d}%){to_note}"
        )

    # Sanity check: 10 genuine M-209 keystreams MUST return 10/10 SAT
    genuine_sat = 0
    for _ in range(10):
        pins = [[rng.randint(0, 1) for _ in range(L)] for L in M209_WHEELS]
        ks = {
            pos: sum(mc_lugs[w] * pins[w][pos % M209_WHEELS[w]] for w in range(6)) % 26
            for pos in CRIB_POSITIONS
        }
        st, _, _ = solve_m209_csp(ks, mc_lugs)
        if st == "SAT":
            genuine_sat += 1
    print(f"\n  Solver sanity check (10 genuine M-209 keystreams, lugs={mc_lugs}): {genuine_sat}/10 SAT")

    # 3. Permutation sweep across 5 classic M-209 lug sets (2,880 unique wheel assignments)
    print("\n[H12.2c] Classic M-209 Lug-Permutation Sweep (2,880 unique wheel assignments)")
    print("-" * 78)
    base_classic = [
        (1, 1, 2, 4, 8, 11),
        (1, 2, 3, 5, 6, 10),
        (1, 2, 4, 5, 7, 8),
        (1, 1, 2, 3, 7, 13),
        (1, 2, 3, 4, 7, 10),
    ]
    all_perms: list[tuple[int, ...]] = []
    seen_p: set[tuple[int, ...]] = set()
    for base in base_classic:
        for perm in set(permutations(base)):
            if perm not in seen_p:
                seen_p.add(perm)
                all_perms.append(perm)

    perm_hits: dict[str, list[tuple[tuple[int, ...], float, str]]] = {}
    for t_idx, (t_name, shifts) in enumerate(targets):
        alpha = STD_ALPHABET if t_idx < 2 else KRYPTOS_ALPHABET
        idx_map = {ch: i for i, ch in enumerate(alpha)}
        m209_off = 1 if (t_idx % 2 == 1) else 0
        hits = []
        for lugs in all_perms:
            st, _, pin_map = solve_m209_csp(shifts, lugs, node_limit=10000)
            if st == "SAT" and pin_map is not None:
                # Decrypt full 97-char K4 setting untouched 25 pins to 0 (and also check 1)
                best_pt_ioc = 0.0
                best_pt = ""
                for fill in (0, 1):
                    pt_chars = []
                    for pos, c_ch in enumerate(K4_CIPHERTEXT):
                        k_val = sum(
                            lugs[w] * pin_map.get((w, pos % M209_WHEELS[w]), fill)
                            for w in range(6)
                        ) % 26
                        p_val = (k_val - m209_off - idx_map[c_ch]) % 26
                        pt_chars.append(alpha[p_val])
                    pt_str = "".join(pt_chars)
                    pt_ioc = index_of_coincidence(pt_str)
                    if pt_ioc > best_pt_ioc:
                        best_pt_ioc = pt_ioc
                        best_pt = pt_str
                hits.append((lugs, best_pt_ioc, best_pt))
        hits.sort(key=lambda x: -x[1])
        perm_hits[t_name] = hits
        if hits:
            top_lugs, top_ioc, top_pt = hits[0]
            print(
                f"  {t_name:28s}: {len(hits):3d}/{len(all_perms)} SAT | "
                f"best 97-char IoC={top_ioc:.5f} (lugs={top_lugs})"
            )
            print(f"      preview: {top_pt[:60]}...")
        else:
            print(f"  {t_name:28s}:   0/{len(all_perms)} SAT")

    return {
        "wheel_iocs": wheel_iocs,
        "dist_summary": dist_summary,
        "csp_results": csp_results,
        "genuine_sat": genuine_sat,
        "perm_hits": perm_hits,
        "total_perms": len(all_perms),
    }


def main() -> None:
    variants = build_variants()
    r_h10 = run_h10(variants)
    r_m138a = run_h12_m138a()
    r_m209 = run_h12_m209()

    print("\n" + "=" * 78)
    print("FINAL SUMMARY")
    print("=" * 78)
    print(
        f"H10 | Repeated keystream substrings (len>=3): {r_h10['rep3_total']} | "
        f"Keyword prefix(>=3) hits: {len(r_h10['prefix3_hits'])} | "
        f"Interrupted-Key DP best (min_seg=3): {r_h10['best_dp'][0]}/24 | "
        f"Running-Key K1/K2/K3 best: {r_h10['rk_best_crib'][0]}/24 "
        f"(IoC={r_h10['rk_best_crib'][1]:.5f}, max_IoC={r_h10['rk_best_ioc'][0]:.5f})"
    )
    print(
        f"H12 | M-138-A strict (d!=0) survivors: {len(r_m138a['surviving_strict'])} "
        f"(max crib=22/24 due to fixed points pos 32 S->S, pos 73 K->K) | "
        f"per-strip (d>=0) survivors: {[n for n, _ in r_m138a['surviving_perstrip']]} | "
        f"bijection survivors: {[n for n, _ in r_m138a['surviving_bijection']]}"
    )


if __name__ == "__main__":
    main()
