"""Experiment H02: Autokey, Progressive Key, and Gromark / Linear Recurrence Keystreams.

Tests four non-periodic / quasi-periodic keystream families against the 24 known K4 crib
characters (EASTNORTHEAST at 21..33, BERLINCLOCK at 63..73) across 6 cipher variants
(Vigenere, Beaufort, Variant Beaufort x STD, KRYPTOS alphabets):

1. Plaintext Autokey (L = 1..12):
   - Direct internal crib pair consistency: key[i + L] == plaintext[i].
   - Exact optimal primer search over all 26^L primers (independent residue classes mod L).
2. Ciphertext Autokey (L = 1..48):
   - Direct consistency check: key[i] == ciphertext[i - L] for all crib positions i >= L.
3. Progressive Key (p = 1..26, delta = 0..25):
   - K[i] = (base[i % p] + delta * (i // p)) mod 26.
   - Exact optimal base key per (variant, p, delta) with constraint-count reporting.
4. Gromark / Fibonacci Linear Recurrence (L = 2..8, M in {10, 26}):
   - k[n] = (k[n - L] + k[n - L + 1]) mod M.
   - Direct local recurrence check inside cribs, invertible window-seeded full keystream
     check, range-bound check for M = 10 (including constant-offset shifts), and exhaustive
     primer search for M = 10 (L = 2..5, including classic 5-digit Gromark) and M = 26 (L = 2..3).
"""

from __future__ import annotations

import sys
from collections import Counter
from itertools import product
from pathlib import Path

# Allow running directly as `python experiments/h02_keystreams.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    recover_key_stream,
)

ALPHABETS: list[tuple[str, str]] = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
]
MODES: list[str] = ["vigenere", "beaufort", "variant"]
CRIB_POSITIONS: list[int] = sorted(CRIB_CHARS.keys())


def build_variants() -> list[dict]:
    """Precompute index maps and required crib key values for all 6 variants."""
    variants = []
    for alpha_name, alpha in ALPHABETS:
        idx = {ch: i for i, ch in enumerate(alpha)}
        ct_vals = [idx[ch] for ch in K4_CIPHERTEXT]
        pt_crib_vals = {pos: idx[ch] for pos, ch in CRIB_CHARS.items()}
        for mode in MODES:
            req_key: dict[int, int] = {}
            for start, word in CRIBS.items():
                ct_slice = K4_CIPHERTEXT[start : start + len(word)]
                ks = recover_key_stream(ct_slice, word, alphabet=alpha, mode=mode)
                for offset, kch in enumerate(ks):
                    req_key[start + offset] = idx[kch]
            variants.append(
                {
                    "name": f"{alpha_name}/{mode}",
                    "alpha_name": alpha_name,
                    "alpha": alpha,
                    "mode": mode,
                    "idx": idx,
                    "ct_vals": ct_vals,
                    "pt_crib_vals": pt_crib_vals,
                    "req_key": req_key,
                }
            )
    return variants


def decrypt_char_val(c_val: int, k_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (c_val - k_val) % 26
    if mode == "beaufort":
        return (k_val - c_val) % 26
    if mode == "variant":
        return (c_val + k_val) % 26
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# 1. Plaintext Autokey (L = 1..12)
# ---------------------------------------------------------------------------
def test_plaintext_autokey(variants: list[dict]) -> dict:
    print("=" * 72)
    print("1. PLAINTEXT AUTOKEY (L = 1..12, 6 variants)")
    print("=" * 72)

    best_pair_ratio = (-1.0, -1, 0, "", 0)  # (ratio, matches, total, variant, L)
    best_pair_count = (-1, 0, "", 0)  # (matches, total, variant, L)
    best_crib_total = (-1, "", 0, "")  # (matches/24, variant, L, primer)
    full_pair_hits = []

    for v in variants:
        req_key = v["req_key"]
        pt_vals = v["pt_crib_vals"]
        ct_vals = v["ct_vals"]
        mode = v["mode"]
        alpha = v["alpha"]

        for L in range(1, 13):
            # (a) Direct pair consistency: key[i + L] == plaintext[i]
            pairs = [
                (i, i + L)
                for i in CRIB_POSITIONS
                if (i + L) in CRIB_CHARS
            ]
            pair_matches = sum(
                1 for i, j in pairs if req_key[j] == pt_vals[i]
            )
            total_pairs = len(pairs)
            ratio = pair_matches / total_pairs if total_pairs else 0.0

            if pair_matches == total_pairs:
                full_pair_hits.append((v["name"], L, pair_matches, total_pairs))
            if (ratio, pair_matches) > (best_pair_ratio[0], best_pair_ratio[1]):
                best_pair_ratio = (ratio, pair_matches, total_pairs, v["name"], L)
            if pair_matches > best_pair_count[0]:
                best_pair_count = (pair_matches, total_pairs, v["name"], L)

            # (b) Exact optimal primer over all 26^L primers (residue classes mod L are independent)
            best_primer_vals = []
            for r in range(L):
                best_r_score = -1
                best_r_val = 0
                for p0 in range(26):
                    k_val = p0
                    score = 0
                    for pos in range(r, len(K4_CIPHERTEXT), L):
                        p_val = decrypt_char_val(ct_vals[pos], k_val, mode)
                        if pos in pt_vals and p_val == pt_vals[pos]:
                            score += 1
                        k_val = p_val
                    if score > best_r_score:
                        best_r_score = score
                        best_r_val = p0
                best_primer_vals.append(best_r_val)

            # Reconstruct full plaintext to verify with check_cribs
            pt_out = [0] * len(K4_CIPHERTEXT)
            for r in range(L):
                k_val = best_primer_vals[r]
                for pos in range(r, len(K4_CIPHERTEXT), L):
                    p_val = decrypt_char_val(ct_vals[pos], k_val, mode)
                    pt_out[pos] = p_val
                    k_val = p_val
            cand_pt = "".join(alpha[x] for x in pt_out)
            matched, _ = check_cribs(cand_pt)
            primer_str = "".join(alpha[x] for x in best_primer_vals)

            if matched > best_crib_total[0]:
                best_crib_total = (matched, v["name"], L, primer_str)

    print(
        f"Best internal pair match count : {best_pair_count[0]}/{best_pair_count[1]} "
        f"({best_pair_count[2]}, L={best_pair_count[3]})"
    )
    print(
        f"Best internal pair match ratio : {best_pair_ratio[1]}/{best_pair_ratio[2]} "
        f"({best_pair_ratio[0]:.1%}, {best_pair_ratio[3]}, L={best_pair_ratio[4]})"
    )
    print(f"Full pair consistency hits     : {full_pair_hits if full_pair_hits else 'None'}")
    print(
        f"Exact optimal crib_best (L=1..12): {best_crib_total[0]}/24 "
        f"({best_crib_total[1]}, L={best_crib_total[2]}, primer={best_crib_total[3]})"
    )
    print()

    return {
        "best_pair_count": best_pair_count,
        "best_pair_ratio": best_pair_ratio,
        "full_pair_hits": full_pair_hits,
        "best_crib_total": best_crib_total,
    }


# ---------------------------------------------------------------------------
# 2. Ciphertext Autokey (L = 1..48)
# ---------------------------------------------------------------------------
def test_ciphertext_autokey(variants: list[dict]) -> dict:
    print("=" * 72)
    print("2. CIPHERTEXT AUTOKEY (L = 1..48, 6 variants)")
    print("=" * 72)

    best_full24 = (-1, "", 0)  # L <= 21 where all 24 cribs are constrained
    best_all_L_count = (-1, 0, "", 0)  # (constrained_matches, constrained_total, variant, L)
    best_all_L_ratio = (-1.0, -1, 0, "", 0)
    top_hits = []

    for v in variants:
        req_key = v["req_key"]
        ct_vals = v["ct_vals"]

        for L in range(1, 49):
            constrained = [i for i in CRIB_POSITIONS if i >= L]
            matches = sum(1 for i in constrained if req_key[i] == ct_vals[i - L])
            total = len(constrained)
            ratio = matches / total if total else 0.0

            if L <= 21 and matches > best_full24[0]:
                best_full24 = (matches, v["name"], L)
            if matches > best_all_L_count[0]:
                best_all_L_count = (matches, total, v["name"], L)
            if (ratio, matches) > (best_all_L_ratio[0], best_all_L_ratio[1]):
                best_all_L_ratio = (ratio, matches, total, v["name"], L)
            if matches >= 4:
                top_hits.append((matches, total, ratio, v["name"], L))

    top_hits.sort(key=lambda x: (-x[0], -x[2], x[4]))

    print(
        f"Best (L=1..21, all 24 constrained): {best_full24[0]}/24 "
        f"({best_full24[1]}, L={best_full24[2]})"
    )
    print(
        f"Best constrained count (L=1..48)  : {best_all_L_count[0]}/{best_all_L_count[1]} "
        f"({best_all_L_count[2]}, L={best_all_L_count[3]})"
    )
    print(
        f"Best constrained ratio (L=1..48)  : {best_all_L_ratio[1]}/{best_all_L_ratio[2]} "
        f"({best_all_L_ratio[0]:.1%}, {best_all_L_ratio[3]}, L={best_all_L_ratio[4]})"
    )
    print("Top hits (constrained matches >= 4):")
    for m, tot, r, name, L in top_hits[:8]:
        print(f"  {name:16s} L={L:2d} -> {m:2d}/{tot:2d} ({r:.1%})")
    print()

    return {
        "best_full24": best_full24,
        "best_all_L_count": best_all_L_count,
        "best_all_L_ratio": best_all_L_ratio,
        "top_hits": top_hits[:10],
    }


# ---------------------------------------------------------------------------
# 3. Progressive Key (p = 1..26, delta = 0..25)
# ---------------------------------------------------------------------------
def test_progressive_key(variants: list[dict]) -> dict:
    print("=" * 72)
    print("3. PROGRESSIVE KEY: K[i] = (base[i % p] + delta * (i // p)) mod 26")
    print("   (p = 1..26, delta = 0..25, 6 variants)")
    print("=" * 72)

    hits_24 = []
    best_by_p: dict[int, tuple] = {}

    for p in range(1, 27):
        groups_pos: dict[int, list[int]] = {}
        for pos in CRIB_POSITIONS:
            groups_pos.setdefault(pos % p, []).append(pos)
        constraints = 24 - len(groups_pos)

        best_p = (-1, "", 0, constraints)  # (matches, variant, delta, constraints)

        for v in variants:
            req_key = v["req_key"]
            for delta in range(26):
                matches = 0
                for positions in groups_pos.values():
                    if len(positions) == 1:
                        matches += 1
                    else:
                        counts = Counter(
                            (req_key[pos] - delta * (pos // p)) % 26
                            for pos in positions
                        )
                        matches += counts.most_common(1)[0][1]

                if matches > best_p[0]:
                    best_p = (matches, v["name"], delta, constraints)
                if matches == 24:
                    hits_24.append((p, constraints, v["name"], delta))

        best_by_p[p] = best_p

    print(f"{'p':>2s} | {'constraints':>11s} | {'best':>5s} | {'variant':>16s} | {'delta':>5s}")
    print("-" * 52)
    for p in range(1, 27):
        m, name, delta, constr = best_by_p[p]
        flag = "  <-- 24/24" if m == 24 else ""
        print(f"{p:2d} | {constr:11d} | {m:2d}/24 | {name:>16s} | {delta:5d}{flag}")

    print()
    print(f"Total 24/24 hits across p=1..26: {len(hits_24)}")
    for p, constr, name, delta in hits_24:
        print(f"  p={p:2d} (constraints={constr:2d}), {name:16s}, delta={delta:2d}")
    print()

    return {
        "best_by_p": best_by_p,
        "hits_24": hits_24,
    }


# ---------------------------------------------------------------------------
# 4. Gromark / Fibonacci Linear Recurrence (L = 2..8, M in {10, 26})
# ---------------------------------------------------------------------------
def build_recurrence_matrix(L: int, M: int, length: int = 97) -> list[list[int]]:
    """Return matrix A of shape (length, L) where k[n] = sum(A[n][j]*primer[j]) mod M."""
    A = [[0] * L for _ in range(length)]
    for j in range(L):
        A[j][j] = 1
    for n in range(L, length):
        row_a = A[n - L]
        row_b = A[n - L + 1]
        A[n] = [(row_a[j] + row_b[j]) % M for j in range(L)]
    return A


def generate_from_window(start: int, seed: list[int], M: int, length: int = 97) -> list[int]:
    """Propagate k[n] = (k[n-L] + k[n-L+1]) mod M forward and backward from a length-L window."""
    L = len(seed)
    k = [0] * length
    for j, val in enumerate(seed):
        k[start + j] = val % M
    # Forward
    for n in range(start + L, length):
        k[n] = (k[n - L] + k[n - L + 1]) % M
    # Backward: k[n - L] = (k[n] - k[n - L + 1]) mod M
    for n in range(start + L - 1, L - 1, -1):
        k[n - L] = (k[n] - k[n - L + 1]) % M
    return k


def test_gromark(variants: list[dict]) -> dict:
    print("=" * 72)
    print("4. GROMARK / FIBONACCI RECURRENCE: k[n] = (k[n-L] + k[n-L+1]) mod M")
    print("   (L = 2..8, M in {10, 26}, 6 variants)")
    print("=" * 72)

    # 4a. Range check for M = 10 (raw values 0..9, and shifted by constant offset 0..25)
    print("[4a] M=10 value-range upper bounds (out of 24 cribs):")
    m10_bounds = {}
    for v in variants:
        req = v["req_key"]
        raw_in_0_9 = sum(1 for pos in CRIB_POSITIONS if req[pos] < 10)
        best_shifted = max(
            (sum(1 for pos in CRIB_POSITIONS if (req[pos] - off) % 26 < 10), off)
            for off in range(26)
        )
        m10_bounds[v["name"]] = (raw_in_0_9, best_shifted)
        print(
            f"  {v['name']:16s}: raw in 0..9 = {raw_in_0_9:2d}/24 | "
            f"best shifted (offset={best_shifted[1]:2d}) = {best_shifted[0]:2d}/24"
        )
    print()

    # 4b. Direct local recurrence check inside cribs
    print("[4b] Direct local recurrence checks inside cribs (L = 2..8):")
    local_best = {10: (-1.0, -1, 0, "", 0), 26: (-1.0, -1, 0, "", 0)}
    local_full_hits = []
    for M in (10, 26):
        for L in range(2, 9):
            test_positions = [
                n
                for n in CRIB_POSITIONS
                if (n - L) in CRIB_CHARS and (n - L + 1) in CRIB_CHARS
            ]
            total = len(test_positions)
            for v in variants:
                req = v["req_key"]
                # Strict check: req[n] == (req[n-L] + req[n-L+1]) % M
                # (for M=10, this requires req[n] < 10 automatically; we also check mod-10 residue)
                strict_matches = sum(
                    1
                    for n in test_positions
                    if req[n] == (req[n - L] + req[n - L + 1]) % M
                )
                ratio = strict_matches / total if total else 0.0
                if strict_matches == total:
                    local_full_hits.append((M, L, v["name"], strict_matches, total))
                if (ratio, strict_matches) > (local_best[M][0], local_best[M][1]):
                    local_best[M] = (ratio, strict_matches, total, v["name"], L)
        r, m, tot, name, L = local_best[M]
        print(f"  M={M:2d} best local recurrence: {m}/{tot} ({r:.1%}, {name}, L={L})")
    print(f"  Full local recurrence hits (all equations satisfied): {local_full_hits if local_full_hits else 'None'}")
    print()

    # 4c. Window-seeded full keystream check (L = 2..8, M in {10, 26})
    print("[4c] Window-seeded full keystream crib matches (L = 2..8):")
    window_best = {10: (-1, "", 0, 0, []), 26: (-1, "", 0, 0, [])}
    for M in (10, 26):
        for L in range(2, 9):
            # All contiguous length-L windows inside EASTNORTHEAST or BERLINCLOCK
            windows = [
                s
                for s in CRIB_POSITIONS
                if all((s + j) in CRIB_CHARS for j in range(L))
            ]
            for v in variants:
                req = v["req_key"]
                for s in windows:
                    seed = [req[s + j] for j in range(L)]
                    if M == 10 and any(x >= 10 for x in seed):
                        continue
                    ks = generate_from_window(s, seed, M)
                    matches = sum(1 for pos in CRIB_POSITIONS if ks[pos] == req[pos])
                    if matches > window_best[M][0]:
                        window_best[M] = (matches, v["name"], L, s, ks[:L])
        m, name, L, s, primer = window_best[M]
        print(
            f"  M={M:2d} best window-seeded: {m:2d}/24 "
            f"({name}, L={L}, seeded at pos {s}, primer={primer})"
        )
    print()

    # 4d. Exhaustive primer search: M=10 (L=2..5) and M=26 (L=2..3)
    print("[4d] Exhaustive primer search:")
    exhaustive_best = {}

    for M, max_L in ((10, 5), (26, 3)):
        for L in range(2, max_L + 1):
            A = build_recurrence_matrix(L, M)
            # Extract only the 24 crib rows
            A_crib = [A[pos] for pos in CRIB_POSITIONS]

            best_score = -1
            best_info = None

            # Precompute target tuples per variant; for M=10 skip positions where req >= 10
            var_targets = []
            for v in variants:
                req = v["req_key"]
                if M == 10:
                    active = [
                        (A[pos], req[pos])
                        for pos in CRIB_POSITIONS
                        if req[pos] < 10
                    ]
                else:
                    active = [(A[pos], req[pos]) for pos in CRIB_POSITIONS]
                var_targets.append((v["name"], active))

            # Iterate all M^L primers
            for primer in product(range(M), repeat=L):
                # Compute k at all 24 crib positions once per primer
                ks_crib = [
                    sum(row[j] * primer[j] for j in range(L)) % M
                    for row in A_crib
                ]
                for v_idx, v in enumerate(variants):
                    req = v["req_key"]
                    score = sum(
                        1
                        for idx_c, pos in enumerate(CRIB_POSITIONS)
                        if ks_crib[idx_c] == req[pos]
                    )
                    if score > best_score:
                        best_score = score
                        best_info = (score, v["name"], L, list(primer))

            exhaustive_best[(M, L)] = best_info
            sc, name, _, pr = best_info
            print(
                f"  M={M:2d}, L={L} ({M**L:7d} primers): best = {sc:2d}/24 "
                f"({name}, primer={pr})"
            )

    print()
    return {
        "m10_bounds": m10_bounds,
        "local_best": local_best,
        "local_full_hits": local_full_hits,
        "window_best": window_best,
        "exhaustive_best": exhaustive_best,
    }


def main() -> None:
    variants = build_variants()
    r1 = test_plaintext_autokey(variants)
    r2 = test_ciphertext_autokey(variants)
    r3 = test_progressive_key(variants)
    r4 = test_gromark(variants)

    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"Plaintext Autokey (L=1..12) best crib_best : {r1['best_crib_total'][0]}/24 "
          f"(best internal pair consistency: {r1['best_pair_count'][0]}/{r1['best_pair_count'][1]})")
    print(f"Ciphertext Autokey (L=1..21) best crib_best: {r2['best_full24'][0]}/24 "
          f"(L=1..48 best constrained: {r2['best_all_L_count'][0]}/{r2['best_all_L_count'][1]})")
    prog_le18 = max((r3["best_by_p"][p][0], p) for p in range(1, 19))
    prog_all = max((r3["best_by_p"][p][0], p) for p in range(1, 27))
    print(f"Progressive Key best (p=1..18)             : {prog_le18[0]}/24 (at p={prog_le18[1]})")
    print(f"Progressive Key best (p=1..26)             : {prog_all[0]}/24 (at p={prog_all[1]}; "
          f"24/24 hits: {len(r3['hits_24'])})")
    gromark_best_m10 = max(
        r4["window_best"][10][0],
        *(v[0] for (m, _), v in r4["exhaustive_best"].items() if m == 10),
    )
    gromark_best_m26 = max(
        r4["window_best"][26][0],
        *(v[0] for (m, _), v in r4["exhaustive_best"].items() if m == 26),
    )
    print(f"Gromark M=10 best crib_best                : {gromark_best_m10}/24")
    print(f"Gromark M=26 best crib_best                : {gromark_best_m26}/24")


if __name__ == "__main__":
    main()
