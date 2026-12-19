"""Experiment H83: Pre-Encryption Vowel Extraction / Separation Masking.

Pure cryptanalysis experiment for Kryptos K4.

Models Ed Scheidt's "disguise English" literally via Pre-Encryption Vowel/Consonant
Rearrangement:
  Part A: Global Split ([all vowels] + [all consonants], or [all consonants] + [all vowels],
          and reversed halves):
    - A1: Key-independent periodic IoC detector on prefix/suffix zones (p = 1..15, k = 25..45)
    - A2: Kryptos keyword bank (p = 1..15) x (STD, KRYPTOS) x (Vig, Beau, Var)
    - A3: Exact optimal-shift arbitrary periodic keys (p = 1..10) vs null baseline
    - A4: Columnar transpositions (w = 2..6, all 872 perms fwd/inv) + rail/K3 rotations
          x Global Split x Periodic Polyalphabetic (both orders: Trans-outer & Sub-outer)
  Part B: Block-Level Vowel Separation (block_size = 7..31, vowels moved to front/back)
          x Periodic Polyalphabetic (p = 1..12):
    - B1: Key-independent core-vowel periodic IoC (p = 1..12)
    - B2: Kryptos keyword bank (p = 1..12) x (STD, KRYPTOS) x (Vig, Beau, Var)
    - B3: Exact optimal-shift arbitrary periodic keys (p = 1..10) vs null baseline
  Part C: Vowel-Consonant Interleaving (V,C,V,C... / C,V,C... / general q = 2..10):
    - C1: Direct K4 per-residue IoC spike detector (p = 2..10, full 97 & prefix 72)
    - C2: Kryptos keywords & optimal-shift alternating vowel-frequency spikes
    - C3: Transpositions (w = 2..6 columnar + rail/K3) x Interleaving (p = 2..10)
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import (  # noqa: E402
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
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

VOWELS_5 = frozenset("AEIOU")
VOWELS_6 = frozenset("AEIOUY")

# Expected crib vowel/consonant substrings under global split
# EASTNORTHEAST -> V: EAOEA (5), C: STNRTHST (8)
# BERLINCLOCK   -> V: EIO   (3), C: BRLNCLCK (8)
CRIB_V1, CRIB_V2 = "EAOEA", "EIO"
CRIB_C1, CRIB_C2 = "STNRTHST", "BRLNCLCK"

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")

KRYPTOS_KEYWORDS: list[str] = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "SHADOW",
    "ILLUSION",
    "IQLUSION",
    "DESPARATLY",
    "UNDERGRUUND",
    "LUCID",
    "MEMORY",
    "MAGNETIC",
    "COMPASS",
    "NORTHEAST",
    "WEBSTER",
    "LANGLEY",
    "ENIGMA",
    "VERDIGRIS",
    "MEDUSA",
    "CARTER",
    "HOWARD",
    "TOMB",
    "PHARAOH",
    "PYRAMID",
    "OBELISK",
    "EGYPT",
    "BERLIN",
    "CLOCK",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "LIGHT",
    "FORCES",
    "BETWEEN",
    "SUBTLE",
    "SHADING",
    "ABSENCE",
    "NUANCE",
    "LAYER",
    "TWO",
    "INVISIBLE",
    "TOTALLY",
    "BURIED",
    "LOCATION",
    "COORDINATES",
    "UNKNOWN",
    "SLOWLY",
    "PASSAGE",
    "DEBRIS",
    "DOORWAY",
    "CANDLE",
    "FLAME",
    "WONDERFUL",
    "THINGS",
    "CIA",
    "VIRGINIA",
    "SCULPTURE",
    "COPPER",
    "GRANITE",
    "LODESTONE",
    "WHIRLPOOL",
    "QUAGMIRE",
    "VIGENERE",
    "BEAUFORT",
]
# Filter to period 1..15 and deduplicate
KRYPTOS_KEYWORDS = sorted(
    {kw.upper() for kw in KRYPTOS_KEYWORDS if 1 <= len(kw) <= 15},
    key=lambda s: (len(s), s),
)


def text_to_arr(text: str, alphabet: str = STD_ALPHABET) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text.upper()], dtype=np.uint8)


def arr_to_text(arr: Sequence[int] | np.ndarray, alphabet: str = STD_ALPHABET) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def decrypt_poly(text: str, key: str, mode: str, alphabet: str) -> str:
    if mode == "vigenere":
        return vigenere_decrypt(text, key, alphabet)
    if mode == "beaufort":
        return beaufort_decrypt(text, key, alphabet)
    if mode == "variant":
        return variant_beaufort_decrypt(text, key, alphabet)
    raise ValueError(mode)


def vowel_mask_for_alphabet(alphabet: str, vowel_set: frozenset[str]) -> np.ndarray:
    return np.array([1 if ch in vowel_set else 0 for ch in alphabet], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Fast Vectorized Periodic IoC Utilities
# ---------------------------------------------------------------------------


def pooled_periodic_ioc_1d(arr: np.ndarray, period: int) -> float:
    """Exact pooled periodic IoC of a 1D uint8 array (values 0..25)."""
    num = 0
    den = 0
    for r in range(period):
        sub = arr[r::period]
        m = sub.size
        if m >= 2:
            counts = np.bincount(sub, minlength=26)
            num += int(np.sum(counts * (counts - 1)))
            den += m * (m - 1)
    return num / den if den > 0 else 0.0


def pooled_periodic_ioc_batch(X: np.ndarray, period: int) -> np.ndarray:
    """Vectorized pooled periodic IoC for batch X of shape (M, L), uint8."""
    M, L = X.shape
    num = np.zeros(M, dtype=np.int32)
    den = 0
    for r in range(period):
        sub = X[:, r::period]
        m = sub.shape[1]
        if m >= 2:
            # Pairwise equality matrix: (M, m, m)
            eq = sub[:, :, None] == sub[:, None, :]
            num += eq.sum(axis=(1, 2), dtype=np.int32) - m
            den += m * (m - 1)
    if den == 0:
        return np.zeros(M, dtype=np.float64)
    return num.astype(np.float64) / float(den)


def max_residue_ioc_batch(X: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_ioc, argmax_r) across residue classes r=0..period-1 for batch X (M, L)."""
    M = X.shape[0]
    best_ioc = np.zeros(M, dtype=np.float64)
    best_r = np.zeros(M, dtype=np.int32)
    for r in range(period):
        sub = X[:, r::period]
        m = sub.shape[1]
        if m < 2:
            continue
        eq = sub[:, :, None] == sub[:, None, :]
        pairs = eq.sum(axis=(1, 2), dtype=np.int32) - m
        ioc = pairs.astype(np.float64) / float(m * (m - 1))
        mask = ioc > best_ioc
        best_ioc[mask] = ioc[mask]
        best_r[mask] = r
    return best_ioc, best_r


# ---------------------------------------------------------------------------
# Transposition Bank (w = 2..6 columnar fwd/inv + rail fence + reverse + K3)
# ---------------------------------------------------------------------------


def columnar_encrypt_perm(n: int, order: Sequence[int]) -> list[int]:
    """Return perm such that out[i] = inp[perm[i]] for columnar encrypt."""
    w = len(order)
    perm: list[int] = []
    for col in order:
        perm.extend(range(col, n, w))
    return perm


def invert_perm(perm: Sequence[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def rail_fence_perm(n: int, rails: int) -> list[int]:
    buckets: list[list[int]] = [[] for _ in range(rails)]
    r = 0
    step = 1
    for i in range(n):
        buckets[r].append(i)
        if r == 0:
            step = 1
        elif r == rails - 1:
            step = -1
        r += step
    return [idx for b in buckets for idx in b]


def build_transposition_bank(n: int = N) -> tuple[np.ndarray, list[str]]:
    """Build deduplicated array of permutations (M, n) and their human labels."""
    seen: dict[tuple[int, ...], str] = {}

    def add(perm: Sequence[int], label: str) -> None:
        t = tuple(perm)
        if t not in seen:
            seen[t] = label

    add(list(range(n)), "identity")
    add(list(range(n - 1, -1, -1)), "reverse")

    # Columnar w = 2..6 (both encrypt and decrypt directions)
    for w in range(2, 7):
        for order in itertools.permutations(range(w)):
            enc = columnar_encrypt_perm(n, order)
            dec = invert_perm(enc)
            ord_s = "".join(str(x) for x in order)
            add(dec, f"col_dec_w{w}_{ord_s}")
            add(enc, f"col_enc_w{w}_{ord_s}")

    # Rail fence rails = 2..8
    for rails in range(2, 9):
        enc = rail_fence_perm(n, rails)
        dec = invert_perm(enc)
        add(dec, f"rail_dec_{rails}")
        add(enc, f"rail_enc_{rails}")

    # K3-style grid rotations (rows x cols >= 97, reading CW/CCW skipping out-of-range)
    for rows, cols in [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]:
        # CW 90: new[c][rows-1-r] = old[r][c]
        cw = []
        for c in range(cols):
            for r in range(rows - 1, -1, -1):
                idx = r * cols + c
                if idx < n:
                    cw.append(idx)
        add(cw, f"grid_cw_{rows}x{cols}")
        add(invert_perm(cw), f"grid_cw_inv_{rows}x{cols}")
        ccw = []
        for c in range(cols - 1, -1, -1):
            for r in range(rows):
                idx = r * cols + c
                if idx < n:
                    ccw.append(idx)
        add(ccw, f"grid_ccw_{rows}x{cols}")
        add(invert_perm(ccw), f"grid_ccw_inv_{rows}x{cols}")

    labels = list(seen.values())
    perms = np.array(list(seen.keys()), dtype=np.int32)
    return perms, labels


# ---------------------------------------------------------------------------
# Split-Crib Scoring (for Global Vowel/Consonant Split)
# ---------------------------------------------------------------------------


def best_ordered_pair_score(zone: str, s1: str, s2: str) -> int:
    """Max matching characters for placing s1 before s2 (non-overlapping) in zone."""
    L = len(zone)
    l1, l2 = len(s1), len(s2)
    if L < l1 + l2:
        return 0
    # Compute match count for s1 at every start i
    m1 = [
        sum(1 for k in range(l1) if zone[i + k] == s1[k])
        for i in range(L - l1 - l2 + 1)
    ]
    # Compute match count for s2 at every start j
    m2 = [
        sum(1 for k in range(l2) if zone[j + k] == s2[k])
        for j in range(l1, L - l2 + 1)
    ]
    # Suffix max of m2
    suf = [0] * len(m2)
    cur = -1
    for idx in range(len(m2) - 1, -1, -1):
        if m2[idx] > cur:
            cur = m2[idx]
        suf[idx] = cur
    best = 0
    for i in range(len(m1)):
        sc = m1[i] + suf[i]
        if sc > best:
            best = sc
    return best


def global_split_crib_score(text: str, k: int, v_first: bool) -> int:
    """Score best crib match (out of 24) under global split at k (normal or reversed halves)."""
    if v_first:
        v_zone, c_zone = text[:k], text[k:]
    else:
        c_zone, v_zone = text[:k], text[k:]
    v_sc = max(
        best_ordered_pair_score(v_zone, CRIB_V1, CRIB_V2),
        best_ordered_pair_score(v_zone[::-1], CRIB_V1, CRIB_V2),
    )
    c_sc = max(
        best_ordered_pair_score(c_zone, CRIB_C1, CRIB_C2),
        best_ordered_pair_score(c_zone[::-1], CRIB_C1, CRIB_C2),
    )
    return v_sc + c_sc


# ---------------------------------------------------------------------------
# Optimal-Shift Solver for Arbitrary Periodic Keys
# ---------------------------------------------------------------------------


def optimal_shift_zone_purity(
    arr: np.ndarray,
    is_v_zone: np.ndarray,
    period: int,
    mode: str,
    vowel_lut: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Find exact optimal key K[0..period-1] maximizing balanced vowel/consonant purity.

    arr: uint8 array of ciphertext indices (len N)
    is_v_zone: bool array (len N), True where plaintext should be vowel, False where consonant
    Returns: (v_purity, c_purity, balanced_purity, decrypted_arr)
    """
    n_v = int(np.sum(is_v_zone))
    n_c = int(arr.size - n_v)
    if n_v == 0 or n_c == 0:
        return 0.0, 0.0, 0.0, arr.copy()

    w_v = 1.0 / n_v
    w_c = 1.0 / n_c
    dec = np.empty_like(arr)
    shifts = np.arange(26, dtype=np.int16)[:, None]  # (26, 1)

    for r in range(period):
        idx = np.arange(r, arr.size, period)
        sub = arr[idx].astype(np.int16)[None, :]  # (1, m)
        if mode == "vigenere":
            cand = (sub - shifts) % 26
        elif mode == "beaufort":
            cand = (shifts - sub) % 26
        else:  # variant
            cand = (sub + shifts) % 26
        is_v_dec = vowel_lut[cand]  # (26, m)
        z_mask = is_v_zone[idx]  # (m,)
        v_hits = is_v_dec[:, z_mask].sum(axis=1) if np.any(z_mask) else np.zeros(26)
        c_hits = (1 - is_v_dec[:, ~z_mask]).sum(axis=1) if np.any(~z_mask) else np.zeros(26)
        score = w_v * v_hits + w_c * c_hits
        best_k = int(np.argmax(score))
        dec[idx] = cand[best_k].astype(np.uint8)

    dec_v = vowel_lut[dec]
    v_pur = float(dec_v[is_v_zone].mean())
    c_pur = float((1 - dec_v[~is_v_zone]).mean())
    return v_pur, c_pur, 0.5 * (v_pur + c_pur), dec


# ---------------------------------------------------------------------------
# Synthetic Self-Test
# ---------------------------------------------------------------------------


def make_synthetic_plaintext() -> str:
    """97-char English plaintext with EASTNORTHEAST (21..33) and BERLINCLOCK (63..73)."""
    p = (
        "THEQUICKBROWNFOXJUMPS"  # 0..20 (21 chars)
        "EASTNORTHEAST"          # 21..33 (13 chars)
        "OVERTHESLEEPINGDOGSINTHEWOODS"  # 34..62 (29 chars -> total 63)
        "BERLINCLOCK"            # 63..73 (11 chars -> total 74)
        "RINGINGLOUDLYATMIDNIGHT"  # 74..96 (23 chars -> total 97)
    )
    assert len(p) == 97
    assert check_cribs(p) == (24, 24)
    return p


def global_vowel_split(text: str, vowel_set: frozenset[str] = VOWELS_5) -> tuple[str, int]:
    vs = [ch for ch in text if ch in vowel_set]
    cs = [ch for ch in text if ch not in vowel_set]
    return "".join(vs + cs), len(vs)


def block_vowel_split(text: str, block_size: int, front: bool = True) -> str:
    out: list[str] = []
    for i in range(0, len(text), block_size):
        blk = text[i : i + block_size]
        vs = [ch for ch in blk if ch in VOWELS_5]
        cs = [ch for ch in blk if ch not in VOWELS_5]
        out.extend(vs + cs if front else cs + vs)
    return "".join(out)


def interleave_cvc(text: str) -> str:
    """Interleave as C, V, C, C, V, C, ... using available vowels and consonants."""
    vs = [ch for ch in text if ch in VOWELS_5]
    cs = [ch for ch in text if ch not in VOWELS_5]
    out: list[str] = []
    vi = ci = 0
    for i in range(len(text)):
        if i % 3 == 1 and vi < len(vs):
            out.append(vs[vi])
            vi += 1
        elif ci < len(cs):
            out.append(cs[ci])
            ci += 1
        else:
            out.append(vs[vi])
            vi += 1
    return "".join(out)


def run_synthetic_selftest(perms: np.ndarray, perm_labels: list[str]) -> dict:
    pt = make_synthetic_plaintext()
    v_lut = vowel_mask_for_alphabet(STD_ALPHABET, VOWELS_5)

    # 1. Global Split + Vigenere (KRYPTOS, p=7)
    split_pt, k_true = global_vowel_split(pt)
    ct1 = vigenere_encrypt(split_pt, "KRYPTOS", STD_ALPHABET)
    arr1 = text_to_arr(ct1, STD_ALPHABET)
    ioc1 = pooled_periodic_ioc_1d(arr1[:k_true], 7)
    dec1 = vigenere_decrypt(ct1, "KRYPTOS", STD_ALPHABET)
    crib1 = global_split_crib_score(dec1, k_true, v_first=True)
    v_pur1 = sum(ch in VOWELS_5 for ch in dec1[:k_true]) / k_true
    c_pur1 = sum(ch not in VOWELS_5 for ch in dec1[k_true:]) / (N - k_true)

    # Optimal-shift recovery (without knowing key)
    zmask1 = np.zeros(N, dtype=bool)
    zmask1[:k_true] = True
    opt_v1, opt_c1, opt_bal1, _ = optimal_shift_zone_purity(arr1, zmask1, 7, "vigenere", v_lut)

    # 2. Global Split + Vigenere (p=7, KRYPTOS) + Columnar (w=5, order=(2,0,4,1,3))
    ct2_pre = vigenere_encrypt(split_pt, "KRYPTOS", STD_ALPHABET)
    enc_perm = columnar_encrypt_perm(N, (2, 0, 4, 1, 3))
    ct2 = "".join(ct2_pre[idx] for idx in enc_perm)
    arr2 = text_to_arr(ct2, STD_ALPHABET)
    X2 = arr2[perms]  # (M, 97)
    iocs2 = pooled_periodic_ioc_batch(X2[:, :k_true], 7)
    best_idx2 = int(np.argmax(iocs2))
    best_ioc2 = float(iocs2[best_idx2])
    best_perm2 = perm_labels[best_idx2]

    # 3. Block-Level Separation (B=15, front) + Vigenere (KRYPTOS, p=7)
    blk_pt = block_vowel_split(pt, 15, front=True)
    ct3 = vigenere_encrypt(blk_pt, "KRYPTOS", STD_ALPHABET)
    arr3 = text_to_arr(ct3, STD_ALPHABET)
    core_w = max(2, int(0.28 * 15))  # 4
    core_idx3 = np.array([i for i in range(N) if (i % 15) < core_w], dtype=np.int32)
    # Periodic IoC on core_idx3 respecting original residue i % 7
    num3 = den3 = 0
    for r in range(7):
        sub = arr3[core_idx3[core_idx3 % 7 == r]]
        if sub.size >= 2:
            cnt = np.bincount(sub, minlength=26)
            num3 += int(np.sum(cnt * (cnt - 1)))
            den3 += int(sub.size * (sub.size - 1))
    ioc3 = num3 / den3 if den3 > 0 else 0.0

    # 4. Interleaving (C,V,C period 3) + Vigenere (SHADOW, p=6)
    int_pt = interleave_cvc(pt)
    ct4 = vigenere_encrypt(int_pt, "SHADOW", STD_ALPHABET)
    arr4 = text_to_arr(ct4, STD_ALPHABET)
    max_r_ioc4, best_r4 = max_residue_ioc_batch(arr4[None, :], 6)

    passed = (
        ioc1 > 0.18
        and v_pur1 == 1.0
        and c_pur1 == 1.0
        and crib1 == 24
        and best_ioc2 > 0.18
        and ioc3 > 0.16
        and float(max_r_ioc4[0]) > 0.18
    )
    return {
        "passed": passed,
        "true_vowel_count": k_true,
        "test1_global_split_vig7": {
            "vowel_zone_periodic_ioc": round(ioc1, 4),
            "keyword_v_purity": round(v_pur1, 4),
            "keyword_c_purity": round(c_pur1, 4),
            "keyword_crib_score": crib1,
            "opt_shift_balanced_purity": round(opt_bal1, 4),
        },
        "test2_global_split_vig5_col5": {
            "detected_ioc": round(best_ioc2, 4),
            "detected_perm": best_perm2,
        },
        "test3_block15_vig7": {
            "core_vowel_periodic_ioc": round(ioc3, 4),
        },
        "test4_interleave_cvc_vig6": {
            "max_residue_ioc": round(float(max_r_ioc4[0]), 4),
            "best_residue": int(best_r4[0]),
        },
    }


# ---------------------------------------------------------------------------
# Part A: Global Vowel/Consonant Split
# ---------------------------------------------------------------------------


def run_part_a(
    k4_std: np.ndarray,
    perms: np.ndarray,
    perm_labels: list[str],
    rng: np.random.Generator,
) -> dict:
    tested = 0

    # --- A1: Direct K4 Key-Independent Periodic IoC (p = 1..15, k = 25..45) ---
    a1_best = {"ioc": 0.0, "period": 0, "k": 0, "side": ""}
    for p in range(1, 16):
        for k in range(25, 46):
            for side, sl in (("prefix", k4_std[:k]), ("suffix", k4_std[N - k :])):
                ioc = pooled_periodic_ioc_1d(sl, p)
                tested += 1
                if ioc > a1_best["ioc"]:
                    a1_best = {"ioc": round(ioc, 4), "period": p, "k": k, "side": side}

    # Null baseline for A1 (200 random shuffles of K4)
    null_a1_maxes = []
    for _ in range(200):
        shuf = rng.permutation(k4_std)
        m = 0.0
        for p in range(1, 16):
            for k in range(25, 46):
                v1 = pooled_periodic_ioc_1d(shuf[:k], p)
                v2 = pooled_periodic_ioc_1d(shuf[N - k :], p)
                if v1 > m:
                    m = v1
                if v2 > m:
                    m = v2
        null_a1_maxes.append(m)
    a1_null_mean = float(np.mean(null_a1_maxes))
    a1_null_std = float(np.std(null_a1_maxes))
    a1_z = (a1_best["ioc"] - a1_null_mean) / (a1_null_std + 1e-9)

    # --- A2: Direct K4 Kryptos Keywords (p = 1..15) x STD/KRYPTOS x Vig/Beau/Var ---
    a2_best_v5 = {"bal_purity": 0.0, "v_purity": 0.0, "c_purity": 0.0, "crib": 0}
    a2_best_v6 = {"bal_purity": 0.0, "v_purity": 0.0, "c_purity": 0.0, "crib": 0}
    a2_best_crib = {"crib": 0}

    for alpha_name, alpha in ALPHABETS.items():
        for mode in MODES:
            for kw in KRYPTOS_KEYWORDS:
                pt = decrypt_poly(K4_CIPHERTEXT, kw, mode, alpha)
                v5 = np.array([1 if ch in VOWELS_5 else 0 for ch in pt], dtype=np.int32)
                v6 = np.array([1 if ch in VOWELS_6 else 0 for ch in pt], dtype=np.int32)
                cs5 = np.cumsum(v5)
                cs6 = np.cumsum(v6)
                tot5, tot6 = int(cs5[-1]), int(cs6[-1])

                for k in range(25, 46):
                    # Prefix = V (len k), Suffix = C (len N-k)
                    vp5 = cs5[k - 1] / k
                    cp5 = ((N - k) - (tot5 - cs5[k - 1])) / (N - k)
                    bal5 = 0.5 * (vp5 + cp5)
                    tested += 2  # prefix-V and suffix-V
                    if bal5 > a2_best_v5["bal_purity"]:
                        sc = global_split_crib_score(pt, k, True)
                        a2_best_v5 = {
                            "bal_purity": round(float(bal5), 4),
                            "v_purity": round(float(vp5), 4),
                            "c_purity": round(float(cp5), 4),
                            "k": k,
                            "side": "prefix_V",
                            "keyword": kw,
                            "mode": mode,
                            "alphabet": alpha_name,
                            "crib": sc,
                        }
                    # Suffix = V (len k), Prefix = C (len N-k)
                    c_len = N - k
                    vp5s = (tot5 - cs5[c_len - 1]) / k
                    cp5s = (c_len - cs5[c_len - 1]) / c_len
                    bal5s = 0.5 * (vp5s + cp5s)
                    if bal5s > a2_best_v5["bal_purity"]:
                        sc = global_split_crib_score(pt, c_len, False)
                        a2_best_v5 = {
                            "bal_purity": round(float(bal5s), 4),
                            "v_purity": round(float(vp5s), 4),
                            "c_purity": round(float(cp5s), 4),
                            "k": c_len,
                            "side": "suffix_V",
                            "keyword": kw,
                            "mode": mode,
                            "alphabet": alpha_name,
                            "crib": sc,
                        }
                    # AEIOUY
                    vp6 = cs6[k - 1] / k
                    cp6 = ((N - k) - (tot6 - cs6[k - 1])) / (N - k)
                    bal6 = 0.5 * (vp6 + cp6)
                    if bal6 > a2_best_v6["bal_purity"]:
                        sc = global_split_crib_score(pt, k, True)
                        a2_best_v6 = {
                            "bal_purity": round(float(bal6), 4),
                            "v_purity": round(float(vp6), 4),
                            "c_purity": round(float(cp6), 4),
                            "k": k,
                            "side": "prefix_V",
                            "keyword": kw,
                            "mode": mode,
                            "alphabet": alpha_name,
                            "crib": sc,
                        }
                    vp6s = (tot6 - cs6[c_len - 1]) / k
                    cp6s = (c_len - cs6[c_len - 1]) / c_len
                    bal6s = 0.5 * (vp6s + cp6s)
                    if bal6s > a2_best_v6["bal_purity"]:
                        sc = global_split_crib_score(pt, c_len, False)
                        a2_best_v6 = {
                            "bal_purity": round(float(bal6s), 4),
                            "v_purity": round(float(vp6s), 4),
                            "c_purity": round(float(cp6s), 4),
                            "k": c_len,
                            "side": "suffix_V",
                            "keyword": kw,
                            "mode": mode,
                            "alphabet": alpha_name,
                            "crib": sc,
                        }
                # Check split crib score at canonical split k=35 (prefix_V) and k=62 (suffix_V)
                for k_c, vf in ((35, True), (37, True), (62, False), (60, False)):
                    sc = global_split_crib_score(pt, k_c, vf)
                    if sc > a2_best_crib["crib"]:
                        a2_best_crib = {
                            "crib": sc,
                            "k": k_c,
                            "v_first": vf,
                            "keyword": kw,
                            "mode": mode,
                            "alphabet": alpha_name,
                        }

    # --- A3: Direct K4 Arbitrary Periodic Keys (p = 1..10) Optimal-Shift vs Null ---
    a3_by_p: dict[int, dict] = {}
    v5_luts = {name: vowel_mask_for_alphabet(a, VOWELS_5) for name, a in ALPHABETS.items()}
    k4_arrs = {name: text_to_arr(K4_CIPHERTEXT, a) for name, a in ALPHABETS.items()}

    for p in range(1, 11):
        best_p = {"bal_purity": 0.0, "v_purity": 0.0, "c_purity": 0.0, "crib": 0}
        for alpha_name, alpha in ALPHABETS.items():
            arr = k4_arrs[alpha_name]
            vlut = v5_luts[alpha_name]
            for mode in MODES:
                for k in range(25, 46, 2):  # step 2 covers 25..45 cleanly
                    for side in ("prefix_V", "suffix_V"):
                        zmask = np.zeros(N, dtype=bool)
                        if side == "prefix_V":
                            zmask[:k] = True
                            split_idx, vf = k, True
                        else:
                            zmask[N - k :] = True
                            split_idx, vf = N - k, False
                        vp, cp, bal, dec = optimal_shift_zone_purity(arr, zmask, p, mode, vlut)
                        tested += 1
                        if bal > best_p["bal_purity"]:
                            dec_txt = arr_to_text(dec, alpha)
                            sc = global_split_crib_score(dec_txt, split_idx, vf)
                            best_p = {
                                "bal_purity": round(bal, 4),
                                "v_purity": round(vp, 4),
                                "c_purity": round(cp, 4),
                                "k": split_idx,
                                "side": side,
                                "mode": mode,
                                "alphabet": alpha_name,
                                "crib": sc,
                            }
        # Quick null baseline for this period p (20 random shuffles, STD vigenere, k=35 prefix_V)
        z35 = np.zeros(N, dtype=bool)
        z35[:35] = True
        null_vals = []
        for _ in range(20):
            shuf = rng.permutation(k4_std)
            _, _, nb, _ = optimal_shift_zone_purity(shuf, z35, p, "vigenere", v5_luts["STD"])
            null_vals.append(nb)
        best_p["null_mean_k35"] = round(float(np.mean(null_vals)), 4)
        best_p["null_max_k35"] = round(float(np.max(null_vals)), 4)
        a3_by_p[p] = best_p

    # --- A4a: Transposition-Outer (Split -> Sub(p) -> Trans) via Key-Independent IoC ---
    X_k4 = k4_std[perms]  # (M, 97)
    M = X_k4.shape[0]
    a4a_best = {"ioc": 0.0, "period": 0, "k": 0, "side": "", "perm": ""}
    k_grid = list(range(26, 46, 2))  # 10 split lengths covering 26..44
    for p in range(1, 11):
        for k in k_grid:
            # prefix [0:k]
            iocs_pre = pooled_periodic_ioc_batch(X_k4[:, :k], p)
            idx_pre = int(np.argmax(iocs_pre))
            tested += M
            if float(iocs_pre[idx_pre]) > a4a_best["ioc"]:
                a4a_best = {
                    "ioc": round(float(iocs_pre[idx_pre]), 4),
                    "period": p,
                    "k": k,
                    "side": "prefix",
                    "perm": perm_labels[idx_pre],
                }
            # suffix [N-k:N]
            iocs_suf = pooled_periodic_ioc_batch(X_k4[:, N - k :], p)
            idx_suf = int(np.argmax(iocs_suf))
            tested += M
            if float(iocs_suf[idx_suf]) > a4a_best["ioc"]:
                a4a_best = {
                    "ioc": round(float(iocs_suf[idx_suf]), 4),
                    "period": p,
                    "k": k,
                    "side": "suffix",
                    "perm": perm_labels[idx_suf],
                }

    # Null baseline for A4a (5 random shuffles of K4 through the exact same M perms)
    null_a4a = []
    for _ in range(5):
        X_null = rng.permutation(k4_std)[perms]
        m_val = 0.0
        for p in range(1, 11):
            for k in (28, 34, 40):
                v1 = float(np.max(pooled_periodic_ioc_batch(X_null[:, :k], p)))
                v2 = float(np.max(pooled_periodic_ioc_batch(X_null[:, N - k :], p)))
                m_val = max(m_val, v1, v2)
        null_a4a.append(m_val)
    a4a_best["null_mean_max"] = round(float(np.mean(null_a4a)), 4)

    # --- A4b: Sub-Outer (Split -> Trans -> Sub(kw)) Vectorized over ALL keywords x M perms ---
    a4b_best = {"bal_purity": 0.0, "v_purity": 0.0, "c_purity": 0.0, "crib": 0}
    k_arr = np.arange(25, 46)  # (21,)
    c_arr = N - k_arr  # (21,)
    for alpha_name, alpha in ALPHABETS.items():
        for mode in MODES:
            for kw in KRYPTOS_KEYWORDS:
                pt = decrypt_poly(K4_CIPHERTEXT, kw, mode, alpha)
                v5 = np.array([1 if ch in VOWELS_5 else 0 for ch in pt], dtype=np.int16)
                tot_v = int(v5.sum())
                if tot_v < 15 or tot_v > 55:
                    tested += M * 2 * len(k_arr)
                    continue
                M_v = v5[perms]  # (M, 97)
                cs = np.cumsum(M_v, axis=1)  # (M, 97)
                # Prefix = V (len k in 25..45)
                v_pre = cs[:, k_arr - 1]  # (M, 21)
                vp_pre = v_pre / k_arr[None, :]
                cp_pre = (c_arr[None, :] - (tot_v - v_pre)) / c_arr[None, :]
                bal_pre = 0.5 * (vp_pre + cp_pre)
                max_pre = float(bal_pre.max())
                tested += M * len(k_arr)
                if max_pre > a4b_best["bal_purity"]:
                    mi, ki = np.unravel_index(int(np.argmax(bal_pre)), bal_pre.shape)
                    k_val = int(k_arr[ki])
                    t_txt = "".join(pt[idx] for idx in perms[mi])
                    sc = global_split_crib_score(t_txt, k_val, True)
                    a4b_best = {
                        "bal_purity": round(max_pre, 4),
                        "v_purity": round(float(vp_pre[mi, ki]), 4),
                        "c_purity": round(float(cp_pre[mi, ki]), 4),
                        "k": k_val,
                        "side": "prefix_V",
                        "keyword": kw,
                        "mode": mode,
                        "alphabet": alpha_name,
                        "perm": perm_labels[mi],
                        "crib": sc,
                    }
                # Suffix = V (len k in 25..45 -> prefix C has len c_arr)
                v_c = cs[:, c_arr - 1]  # vowels in prefix C
                vp_suf = (tot_v - v_c) / k_arr[None, :]
                cp_suf = (c_arr[None, :] - v_c) / c_arr[None, :]
                bal_suf = 0.5 * (vp_suf + cp_suf)
                max_suf = float(bal_suf.max())
                tested += M * len(k_arr)
                if max_suf > a4b_best["bal_purity"]:
                    mi, ki = np.unravel_index(int(np.argmax(bal_suf)), bal_suf.shape)
                    c_len = int(c_arr[ki])
                    t_txt = "".join(pt[idx] for idx in perms[mi])
                    sc = global_split_crib_score(t_txt, c_len, False)
                    a4b_best = {
                        "bal_purity": round(max_suf, 4),
                        "v_purity": round(float(vp_suf[mi, ki]), 4),
                        "c_purity": round(float(cp_suf[mi, ki]), 4),
                        "k": c_len,
                        "side": "suffix_V",
                        "keyword": kw,
                        "mode": mode,
                        "alphabet": alpha_name,
                        "perm": perm_labels[mi],
                        "crib": sc,
                    }

    return {
        "tested": tested,
        "A1_direct_ioc": {
            "best": a1_best,
            "null_mean": round(a1_null_mean, 4),
            "null_std": round(a1_null_std, 4),
            "z_score": round(a1_z, 2),
        },
        "A2_kryptos_keywords": {
            "best_AEIOU": a2_best_v5,
            "best_AEIOUY": a2_best_v6,
            "best_split_crib": a2_best_crib,
        },
        "A3_arbitrary_periodic_opt_shift": a3_by_p,
        "A4a_trans_outer_ioc": a4a_best,
        "A4b_sub_outer_trans_keywords": a4b_best,
    }


# ---------------------------------------------------------------------------
# Part B: Block-Level Vowel Separation (B = 7..31) x Periodic Polyalphabetic
# ---------------------------------------------------------------------------


def block_core_masks(n: int, block_size: int, front: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (v_core, c_core) for block-level vowel separation."""
    v_w = max(2, int(round(0.28 * block_size)))
    c_w = max(3, int(round(0.45 * block_size)))
    idx = np.arange(n)
    rem = idx % block_size
    if front:
        v_core = rem < v_w
        c_core = rem >= (block_size - c_w)
    else:
        v_core = rem >= (block_size - v_w)
        c_core = rem < c_w
    return v_core, c_core


def masked_periodic_ioc(arr: np.ndarray, mask: np.ndarray, period: int) -> float:
    """Pooled periodic IoC on positions where mask is True, grouped by original index % period."""
    pos = np.flatnonzero(mask)
    num = den = 0
    for r in range(period):
        sub = arr[pos[pos % period == r]]
        m = sub.size
        if m >= 2:
            cnt = np.bincount(sub, minlength=26)
            num += int(np.sum(cnt * (cnt - 1)))
            den += m * (m - 1)
    return num / den if den > 0 else 0.0


def run_part_b(k4_std: np.ndarray, rng: np.random.Generator) -> dict:
    tested = 0
    # Precompute block masks for B = 7..31
    b_masks: list[tuple[int, bool, np.ndarray, np.ndarray]] = []
    for B in range(7, 32):
        for front in (True, False):
            vc, cc = block_core_masks(N, B, front)
            b_masks.append((B, front, vc, cc))

    # --- B1: Key-Independent Core-Vowel Periodic IoC (p = 1..12) ---
    b1_best = {"ioc": 0.0, "B": 0, "front": True, "period": 0}
    for B, front, vc, _ in b_masks:
        for p in range(1, 13):
            ioc = masked_periodic_ioc(k4_std, vc, p)
            tested += 1
            if ioc > b1_best["ioc"]:
                b1_best = {"ioc": round(ioc, 4), "B": B, "front": front, "period": p}

    null_b1 = []
    for _ in range(100):
        shuf = rng.permutation(k4_std)
        m = 0.0
        for B, front, vc, _ in b_masks:
            for p in range(1, 13):
                v = masked_periodic_ioc(shuf, vc, p)
                if v > m:
                    m = v
        null_b1.append(m)
    b1_null_mean = float(np.mean(null_b1))
    b1_null_std = float(np.std(null_b1))
    b1_z = (b1_best["ioc"] - b1_null_mean) / (b1_null_std + 1e-9)

    # --- B2: Kryptos Keywords (p = 1..12) x STD/KRYPTOS x Vig/Beau/Var ---
    kw12 = [kw for kw in KRYPTOS_KEYWORDS if len(kw) <= 12]
    b2_best = {"contrast": -1.0, "v_core_purity": 0.0, "c_core_purity": 0.0}
    for alpha_name, alpha in ALPHABETS.items():
        for mode in MODES:
            for kw in kw12:
                pt = decrypt_poly(K4_CIPHERTEXT, kw, mode, alpha)
                v5 = np.array([1 if ch in VOWELS_5 else 0 for ch in pt], dtype=np.float64)
                for B, front, vc, cc in b_masks:
                    vp = float(v5[vc].mean())
                    cp = float((1.0 - v5[cc]).mean())
                    contrast = vp - float(v5[cc].mean())
                    tested += 1
                    if contrast > b2_best["contrast"]:
                        b2_best = {
                            "contrast": round(contrast, 4),
                            "v_core_purity": round(vp, 4),
                            "c_core_purity": round(cp, 4),
                            "B": B,
                            "front": front,
                            "keyword": kw,
                            "mode": mode,
                            "alphabet": alpha_name,
                        }

    # --- B3: Arbitrary Periodic Keys (p = 1..10) Optimal-Shift vs Null ---
    v5_lut = vowel_mask_for_alphabet(STD_ALPHABET, VOWELS_5)
    b3_best = {"bal_purity": 0.0, "v_purity": 0.0, "c_purity": 0.0}
    b3_by_p: dict[int, dict] = {}
    for p in range(1, 11):
        best_p = {"bal_purity": 0.0, "v_purity": 0.0, "c_purity": 0.0}
        for B, front, vc, cc in b_masks:
            # Use v_core as True, c_core as False (ignore boundary middle)
            active = vc | cc
            sub_arr = k4_std[active]
            # Need original residue mod p! Solve residue by residue on active positions
            pos = np.flatnonzero(active)
            is_v_pos = vc[active]
            n_v = int(is_v_pos.sum())
            n_c = int(active.sum()) - n_v
            w_v, w_c = 1.0 / n_v, 1.0 / n_c
            shifts = np.arange(26, dtype=np.int16)[:, None]
            for mode in MODES:
                v_tot = c_tot = 0
                for r in range(p):
                    sel = pos % p == r
                    if not np.any(sel):
                        continue
                    s_arr = sub_arr[sel].astype(np.int16)[None, :]
                    if mode == "vigenere":
                        cand = (s_arr - shifts) % 26
                    elif mode == "beaufort":
                        cand = (shifts - s_arr) % 26
                    else:
                        cand = (s_arr + shifts) % 26
                    iv = v5_lut[cand]
                    zm = is_v_pos[sel]
                    vh = iv[:, zm].sum(axis=1) if np.any(zm) else np.zeros(26)
                    ch = (1 - iv[:, ~zm]).sum(axis=1) if np.any(~zm) else np.zeros(26)
                    bk = int(np.argmax(w_v * vh + w_c * ch))
                    v_tot += int(vh[bk])
                    c_tot += int(ch[bk])
                vp = v_tot / n_v
                cp = c_tot / n_c
                bal = 0.5 * (vp + cp)
                tested += 1
                if bal > best_p["bal_purity"]:
                    best_p = {
                        "bal_purity": round(bal, 4),
                        "v_purity": round(vp, 4),
                        "c_purity": round(cp, 4),
                        "B": B,
                        "front": front,
                        "mode": mode,
                    }
        # Quick null baseline at B=15 front for this p
        vc15, cc15 = block_core_masks(N, 15, True)
        act15 = vc15 | cc15
        pos15 = np.flatnonzero(act15)
        iv15 = vc15[act15]
        nv15, nc15 = int(iv15.sum()), int(act15.sum()) - int(iv15.sum())
        null_vals = []
        shifts = np.arange(26, dtype=np.int16)[:, None]
        for _ in range(20):
            shuf = rng.permutation(k4_std)[act15]
            vt = ct = 0
            for r in range(p):
                sel = pos15 % p == r
                if not np.any(sel):
                    continue
                cand = (shuf[sel].astype(np.int16)[None, :] - shifts) % 26
                iv = v5_lut[cand]
                zm = iv15[sel]
                vh = iv[:, zm].sum(axis=1) if np.any(zm) else np.zeros(26)
                ch = (1 - iv[:, ~zm]).sum(axis=1) if np.any(~zm) else np.zeros(26)
                bk = int(np.argmax(vh / nv15 + ch / nc15))
                vt += int(vh[bk])
                ct += int(ch[bk])
            null_vals.append(0.5 * (vt / nv15 + ct / nc15))
        best_p["null_mean_B15"] = round(float(np.mean(null_vals)), 4)
        b3_by_p[p] = best_p
        if best_p["bal_purity"] > b3_best["bal_purity"]:
            b3_best = {"period": p, **best_p}

    return {
        "tested": tested,
        "B1_core_vowel_ioc": {
            "best": b1_best,
            "null_mean": round(b1_null_mean, 4),
            "null_std": round(b1_null_std, 4),
            "z_score": round(b1_z, 2),
        },
        "B2_kryptos_keywords": b2_best,
        "B3_arbitrary_periodic_opt_shift": b3_by_p,
    }


# ---------------------------------------------------------------------------
# Part C: Vowel-Consonant Interleaving (V,C,V,C... / C,V,C... / q = 2..10)
# ---------------------------------------------------------------------------


def run_part_c(
    k4_std: np.ndarray,
    perms: np.ndarray,
    perm_labels: list[str],
    rng: np.random.Generator,
) -> dict:
    tested = 0

    # --- C1: Direct K4 Per-Residue IoC Spike (p = 2..10, full 97 & prefix 72) ---
    c1_best = {"ioc": 0.0, "period": 0, "residue": 0, "length": 0}
    for L in (97, 72):
        for p in range(2, 11):
            mx, mr = max_residue_ioc_batch(k4_std[None, :L], p)
            tested += p
            if float(mx[0]) > c1_best["ioc"]:
                c1_best = {
                    "ioc": round(float(mx[0]), 4),
                    "period": p,
                    "residue": int(mr[0]),
                    "length": L,
                }

    null_c1 = []
    for _ in range(200):
        shuf = rng.permutation(k4_std)
        m = 0.0
        for L in (97, 72):
            for p in range(2, 11):
                mx, _ = max_residue_ioc_batch(shuf[None, :L], p)
                if float(mx[0]) > m:
                    m = float(mx[0])
        null_c1.append(m)
    c1_null_mean = float(np.mean(null_c1))
    c1_null_std = float(np.std(null_c1))
    c1_z = (c1_best["ioc"] - c1_null_mean) / (c1_null_std + 1e-9)

    # --- C2: Direct K4 Kryptos Keywords Alternating Vowel Spikes (q = 2..5) ---
    c2_best = {"contrast": -1.0, "max_v_rate": 0.0, "min_v_rate": 0.0}
    for alpha_name, alpha in ALPHABETS.items():
        for mode in MODES:
            for kw in KRYPTOS_KEYWORDS:
                pt = decrypt_poly(K4_CIPHERTEXT, kw, mode, alpha)
                v5 = np.array([1 if ch in VOWELS_5 else 0 for ch in pt], dtype=np.float64)
                for q in range(2, 6):
                    for L in (97, 72) if q == 2 else (97,):
                        rates = [float(v5[r:L:q].mean()) for r in range(q)]
                        contrast = max(rates) - min(rates)
                        tested += 1
                        if contrast > c2_best["contrast"]:
                            c2_best = {
                                "contrast": round(contrast, 4),
                                "max_v_rate": round(max(rates), 4),
                                "min_v_rate": round(min(rates), 4),
                                "q": q,
                                "length": L,
                                "keyword": kw,
                                "mode": mode,
                                "alphabet": alpha_name,
                            }

    # --- C3a: Transpositions (w = 2..6 columnar + rail/K3) x Max-Residue IoC (p = 2..10) ---
    X_k4 = k4_std[perms]
    M = X_k4.shape[0]
    c3a_best = {"ioc": 0.0, "period": 0, "residue": 0, "length": 0, "perm": ""}
    for L in (97, 72):
        for p in range(2, 11):
            mx, mr = max_residue_ioc_batch(X_k4[:, :L], p)
            idx = int(np.argmax(mx))
            tested += M * p
            if float(mx[idx]) > c3a_best["ioc"]:
                c3a_best = {
                    "ioc": round(float(mx[idx]), 4),
                    "period": p,
                    "residue": int(mr[idx]),
                    "length": L,
                    "perm": perm_labels[idx],
                }

    null_c3a = []
    for _ in range(5):
        X_null = rng.permutation(k4_std)[perms]
        m_val = 0.0
        for L in (97, 72):
            for p in range(2, 11):
                mx, _ = max_residue_ioc_batch(X_null[:, :L], p)
                v = float(mx.max())
                if v > m_val:
                    m_val = v
        null_c3a.append(m_val)
    c3a_best["null_mean_max"] = round(float(np.mean(null_c3a)), 4)

    # --- C3b: Sub-Outer Kryptos Keywords x Transpositions x Interleaving (q = 2, 3) ---
    c3b_best = {"contrast": -1.0, "max_v_rate": 0.0, "min_v_rate": 0.0}
    for alpha_name, alpha in ALPHABETS.items():
        for mode in MODES:
            for kw in KRYPTOS_KEYWORDS:
                pt = decrypt_poly(K4_CIPHERTEXT, kw, mode, alpha)
                v5 = np.array([1 if ch in VOWELS_5 else 0 for ch in pt], dtype=np.float32)
                M_v = v5[perms]  # (M, 97)
                # q = 2 on prefix 72 (V,C,V,C...)
                r0 = M_v[:, 0:72:2].mean(axis=1)
                r1 = M_v[:, 1:72:2].mean(axis=1)
                diff2 = np.abs(r0 - r1)
                idx2 = int(np.argmax(diff2))
                tested += M
                if float(diff2[idx2]) > c3b_best["contrast"]:
                    c3b_best = {
                        "contrast": round(float(diff2[idx2]), 4),
                        "max_v_rate": round(float(max(r0[idx2], r1[idx2])), 4),
                        "min_v_rate": round(float(min(r0[idx2], r1[idx2])), 4),
                        "q": 2,
                        "length": 72,
                        "keyword": kw,
                        "mode": mode,
                        "alphabet": alpha_name,
                        "perm": perm_labels[idx2],
                    }
                # q = 3 on full 97 (C,V,C...)
                t0 = M_v[:, 0::3].mean(axis=1)
                t1 = M_v[:, 1::3].mean(axis=1)
                t2 = M_v[:, 2::3].mean(axis=1)
                tmax = np.maximum(np.maximum(t0, t1), t2)
                tmin = np.minimum(np.minimum(t0, t1), t2)
                diff3 = tmax - tmin
                idx3 = int(np.argmax(diff3))
                tested += M
                if float(diff3[idx3]) > c3b_best["contrast"]:
                    c3b_best = {
                        "contrast": round(float(diff3[idx3]), 4),
                        "max_v_rate": round(float(tmax[idx3]), 4),
                        "min_v_rate": round(float(tmin[idx3]), 4),
                        "q": 3,
                        "length": 97,
                        "keyword": kw,
                        "mode": mode,
                        "alphabet": alpha_name,
                        "perm": perm_labels[idx3],
                    }

    return {
        "tested": tested,
        "C1_direct_residue_ioc": {
            "best": c1_best,
            "null_mean": round(c1_null_mean, 4),
            "null_std": round(c1_null_std, 4),
            "z_score": round(c1_z, 2),
        },
        "C2_kryptos_keywords": c2_best,
        "C3a_trans_outer_residue_ioc": c3a_best,
        "C3b_sub_outer_trans_interleave": c3b_best,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260410)
    k4_std = text_to_arr(K4_CIPHERTEXT, STD_ALPHABET)
    perms, perm_labels = build_transposition_bank(N)

    print(f"H83 Pre-Encryption Vowel Extraction / Separation Masking")
    print(f"K4 length={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.4f}, "
          f"keywords={len(KRYPTOS_KEYWORDS)}, transpositions={len(perm_labels)}")

    selftest = run_synthetic_selftest(perms, perm_labels)
    print(f"[Self-Test] passed={selftest['passed']} | "
          f"GlobalSplit+Vig7 IoC={selftest['test1_global_split_vig7']['vowel_zone_periodic_ioc']} "
          f"(crib={selftest['test1_global_split_vig7']['keyword_crib_score']}/24) | "
          f"GlobalSplit+Vig5+Col5 IoC={selftest['test2_global_split_vig5_col5']['detected_ioc']} | "
          f"Block15+Vig7 IoC={selftest['test3_block15_vig7']['core_vowel_periodic_ioc']} | "
          f"InterleaveCVC+Vig6 IoC={selftest['test4_interleave_cvc_vig6']['max_residue_ioc']}")
    assert selftest["passed"], f"Synthetic self-test failed: {selftest}"

    part_a = run_part_a(k4_std, perms, perm_labels, rng)
    t_a = time.perf_counter() - t0
    print(f"[Part A] tested={part_a['tested']:,} ({t_a:.2f}s) | "
          f"A1 IoC={part_a['A1_direct_ioc']['best']['ioc']} (z={part_a['A1_direct_ioc']['z_score']}) | "
          f"A2 kw bal={part_a['A2_kryptos_keywords']['best_AEIOU']['bal_purity']} "
          f"v_pur={part_a['A2_kryptos_keywords']['best_AEIOU']['v_purity']} "
          f"crib={part_a['A2_kryptos_keywords']['best_split_crib']['crib']}/24 | "
          f"A4a trans IoC={part_a['A4a_trans_outer_ioc']['ioc']} (null={part_a['A4a_trans_outer_ioc']['null_mean_max']}) | "
          f"A4b trans+kw bal={part_a['A4b_sub_outer_trans_keywords']['bal_purity']} "
          f"v_pur={part_a['A4b_sub_outer_trans_keywords']['v_purity']} "
          f"crib={part_a['A4b_sub_outer_trans_keywords']['crib']}/24")

    part_b = run_part_b(k4_std, rng)
    t_b = time.perf_counter() - t0
    print(f"[Part B] tested={part_b['tested']:,} ({t_b:.2f}s) | "
          f"B1 core IoC={part_b['B1_core_vowel_ioc']['best']['ioc']} (z={part_b['B1_core_vowel_ioc']['z_score']}) | "
          f"B2 kw contrast={part_b['B2_kryptos_keywords']['contrast']} "
          f"(v_core={part_b['B2_kryptos_keywords']['v_core_purity']})")

    part_c = run_part_c(k4_std, perms, perm_labels, rng)
    elapsed = time.perf_counter() - t0
    print(f"[Part C] tested={part_c['tested']:,} ({elapsed:.2f}s) | "
          f"C1 res IoC={part_c['C1_direct_residue_ioc']['best']['ioc']} (z={part_c['C1_direct_residue_ioc']['z_score']}) | "
          f"C2 kw contrast={part_c['C2_kryptos_keywords']['contrast']} | "
          f"C3a trans res IoC={part_c['C3a_trans_outer_residue_ioc']['ioc']} (null={part_c['C3a_trans_outer_residue_ioc']['null_mean_max']}) | "
          f"C3b trans+kw contrast={part_c['C3b_sub_outer_trans_interleave']['contrast']} "
          f"(max_v={part_c['C3b_sub_outer_trans_interleave']['max_v_rate']})")

    total_tested = part_a["tested"] + part_b["tested"] + part_c["tested"]
    crib_best = max(
        part_a["A2_kryptos_keywords"]["best_AEIOU"].get("crib", 0),
        part_a["A2_kryptos_keywords"]["best_AEIOUY"].get("crib", 0),
        part_a["A2_kryptos_keywords"]["best_split_crib"].get("crib", 0),
        part_a["A4b_sub_outer_trans_keywords"].get("crib", 0),
        max(v.get("crib", 0) for v in part_a["A3_arbitrary_periodic_opt_shift"].values()),
    )

    results = {
        "experiment": "H83",
        "title": "Pre-Encryption Vowel Extraction / Separation Masking",
        "elapsed_sec": round(elapsed, 2),
        "total_tested": total_tested,
        "crib_best": crib_best,
        "selftest": selftest,
        "part_a_global_split": part_a,
        "part_b_block_separation": part_b,
        "part_c_interleaving": part_c,
    }

    out_path = Path(__file__).with_name("h83_vowel_extraction_mask_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} | total_tested={total_tested:,} | crib_best={crib_best}/24 | elapsed={elapsed:.2f}s")


if __name__ == "__main__":
    main()
