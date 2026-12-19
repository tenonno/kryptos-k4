r"""Experiment H19: Vowel-Consonant Separation Masking (Japanese Sixes & Twenties
Variant) & Ternary Bitplane (3-Trit) Independent Shifts for Kryptos K4.

Tests two unconventional "masking" hypotheses motivated by Ed Scheidt's
"disguise / mask English" testimony:

  A. Vowel-Consonant Separation Masking (Sixes & Twenties):
     In the 24 K4 crib characters (EASTNORTHEAST + BERLINCLOCK), 8 are vowels
     (A, E, I, O) and 16 are consonants.
     - A1 (Separation Invariant Test): Peel off a simple outer layer
       (Identity, Caesar, Atbash, Affine, Kryptos-keyword Vigenere/Beaufort/
       Variant, exhaustive periodic Vigenere/Beaufort/Variant p=1..15, and
       exhaustive columnar transposition w=2..7 in forward & inverse orders)
       and test whether the 8 crib vowels map cleanly into a size-5/6 subset
       (AEIOU, AEIOUY, or ANY disjoint 5/21 or 6/20 subset).
     - A2 (Direct & Outer-Layered Sixes & Twenties Substitution):
       Test 6-vowel / 20-consonant (and 5-vowel / 21-consonant) independent
       substitution across Caesar/Vigenere/Beaufort/Variant shifts (both
       position-indexed and per-class counter-indexed), directly and after
       outer Caesar or Kryptos-keyword layers.

  B. Ternary Bitplane (3-Trit) Independent Shifts:
     Represent each letter in 0..25 (offset 0, #=26) or 1..26 (offset 1, #=0)
     in base-3: (t0, t1, t2) in {0,1,2}^3 over STD and KRYPTOS.
     - B1: Independent periodic shift mod 3 (p=1..15), both shared-period
       exact 24-crib scoring and independent per-plane periods (p0, p1, p2).
     - B2: Independent & cross-plane autokey mod 3 (lag 1..14, highlighting
       lag 7) for both ciphertext-autokey and plaintext-autokey.
     - B3: Linear combinations mod 3:
       * Static affine M*t_p + b (mod 3)
       * Periodic affine M*t_p + b[i % p] (mod 3) for all 26 non-zero rows
         m_j in Z_3^3 \ {0} and p = 1..15
       * Linear CT-autokey M*t_p + N*t_c[i-L] + b (mod 3) and PT-autokey
         M*t_p + N*t_p[i-L] + b (mod 3) for lag L = 1..14.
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
    index_of_coincidence,
    periodic_ioc,
)

N_K4 = len(K4_CIPHERTEXT)  # 97
CRIB_POSITIONS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
TOTAL_CRIBS = len(CRIB_POSITIONS)  # 24

VOWELS_5 = set("AEIOU")
VOWELS_6 = set("AEIOUY")

CRIB_IS_VOWEL = np.array(
    [CRIB_CHARS[int(p)] in VOWELS_5 for p in CRIB_POSITIONS], dtype=bool
)
CRIB_VOWEL_IDX = np.where(CRIB_IS_VOWEL)[0]   # 8 indices into 0..23
CRIB_CONS_IDX = np.where(~CRIB_IS_VOWEL)[0]   # 16 indices into 0..23

assert len(CRIB_VOWEL_IDX) == 8
assert len(CRIB_CONS_IDX) == 16

ALPHABETS = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")

KRYPTOS_KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SHADOW", "FORCES", "LUCID", "MEMORY", "TISSUE", "ILLUSION", "IQLUSION",
    "DESPARATLY", "UNDERGRUUND", "DIGETAL", "INTERPRETATU", "LAYER", "TWO",
    "SANBORN", "SCHEIDT", "LANGLEY", "CIA", "CLOCK", "BERLIN", "NORTH",
    "EAST", "WELTZEITUHR", "MENGENLEHREUHR", "ENIGMA", "MATRIX", "MASKING",
    "SIXES", "TWENTIES", "JAPANESE", "YAR", "DYAR", "VIRTUALLY", "INVISIBLE",
    "SUBTLE", "SHADING", "ABSENCE", "LIGHT", "NUANCE", "POSITION",
    "COORDINATES", "EGYPT", "CARTER", "TUTANKHAMUN", "SLOWLY", "PASSAGE",
]

# Pre-encoded arrays
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
CT_ARR: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
PT_CRIB_ARR: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][CRIB_CHARS[int(p)]] for p in CRIB_POSITIONS], dtype=np.int16)
    for name in ALPHABETS
}
VOWEL_MASK_5: dict[str, np.ndarray] = {
    name: np.array([ch in VOWELS_5 for ch in alpha], dtype=bool)
    for name, alpha in ALPHABETS.items()
}
VOWEL_MASK_6: dict[str, np.ndarray] = {
    name: np.array([ch in VOWELS_6 for ch in alpha], dtype=bool)
    for name, alpha in ALPHABETS.items()
}

# Precompute residue buckets for p = 1..15
FIXED_BUCKETS: dict[int, list[np.ndarray]] = {}
for _p in range(1, 16):
    FIXED_BUCKETS[_p] = [
        np.where(CRIB_POSITIONS % _p == _r)[0]
        for _r in range(_p)
        if np.any(CRIB_POSITIONS % _p == _r)
    ]


# =============================================================================
# PART A: VOWEL-CONSONANT SEPARATION MASKING (SIXES & TWENTIES)
# =============================================================================

def optimal_subset_sep_score_batch(crib_vals: np.ndarray, k_vowel: int) -> np.ndarray:
    """Exact max separation score (out of 24) over ALL subsets V of size k_vowel.

    crib_vals: shape (N, 24) with values in 0..25.
    For each row, choosing V of size k_vowel gives score:
        16 + sum of top-k_vowel values of (v_cnt[ch] - c_cnt[ch])
    Achieving 24 means S_v and S_c are disjoint and |S_v| <= k_vowel.
    """
    n = crib_vals.shape[0]
    v_vals = crib_vals[:, CRIB_VOWEL_IDX]  # (N, 8)
    c_vals = crib_vals[:, CRIB_CONS_IDX]   # (N, 16)
    rows = np.arange(n)[:, None]
    v_cnt = np.zeros((n, 26), dtype=np.int16)
    c_cnt = np.zeros((n, 26), dtype=np.int16)
    np.add.at(v_cnt, (rows, v_vals), 1)
    np.add.at(c_cnt, (rows, c_vals), 1)
    diff = v_cnt - c_cnt  # (N, 26)
    top_k = np.partition(diff, 26 - k_vowel, axis=1)[:, 26 - k_vowel:]
    return (16 + top_k.sum(axis=1)).astype(np.int16)


def exact_vowel_sep_score_batch(crib_vals: np.ndarray, vmask: np.ndarray) -> np.ndarray:
    """Exact separation score (out of 24) for fixed vowel mask `vmask` (len 26)."""
    is_v = vmask[crib_vals]  # (N, 24)
    return (is_v == CRIB_IS_VOWEL[None, :]).sum(axis=1).astype(np.int16)


def build_columnar_perms(width: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build all w! columnar transposition index arrays of length 97.

    Returns (enc_gather, dec_gather, names):
    - enc_gather[k, i]: index in plaintext placed at ciphertext position i
      (so peeling encryption uses dec_gather = inv(enc_gather))
    - We test BOTH enc_gather and dec_gather as outer-layer peels.
    """
    n_full, rem = divmod(N_K4, width)
    col_lens = [n_full + (1 if c < rem else 0) for c in range(width)]
    # Positions in each column when written row-by-row
    col_pos = [
        np.arange(c, N_K4, width, dtype=np.int32) for c in range(width)
    ]
    perms_list = list(permutations(range(width)))
    m = len(perms_list)
    enc = np.empty((m, N_K4), dtype=np.int32)
    dec = np.empty((m, N_K4), dtype=np.int32)
    names: list[str] = []
    idx_range = np.arange(N_K4, dtype=np.int32)
    for k, perm in enumerate(perms_list):
        arr = np.concatenate([col_pos[c] for c in perm])
        enc[k] = arr
        dec[k, arr] = idx_range
        names.append(f"w{width}:{''.join(str(x) for x in perm)}")
    return enc, dec, names


def score_sixes_twenties_cribs(
    inter_str: str,
    v_alpha: str,
    c_alpha: str,
    max_period: int = 8,
) -> tuple[int, dict]:
    """Given an intermediate 97-char string, score Sixes & Twenties substitution
    (independent V-cycle of size len(v_alpha) and C-cycle of size len(c_alpha))
    across Caesar/Vigenere/Beaufort/Variant for p = 1..max_period, in both
    global-position-indexed and per-class-counter-indexed modes.
    """
    v_idx = {ch: i for i, ch in enumerate(v_alpha)}
    c_idx = {ch: i for i, ch in enumerate(c_alpha)}
    mv = len(v_alpha)
    mc = len(c_alpha)

    # Precompute per-class counters across 0..96
    v_counter = np.zeros(N_K4, dtype=np.int32)
    c_counter = np.zeros(N_K4, dtype=np.int32)
    vc = 0
    cc = 0
    for i, ch in enumerate(inter_str):
        if ch in v_idx:
            v_counter[i] = vc
            vc += 1
        else:
            c_counter[i] = cc
            cc += 1

    # Extract valid crib positions where inter_str[pos] is in the right class
    v_pairs: list[tuple[int, int, int, int]] = []  # (pos, v_cnt, c_val, p_val)
    c_pairs: list[tuple[int, int, int, int]] = []  # (pos, c_cnt, c_val, p_val)
    for pos in CRIB_POSITIONS:
        pos_i = int(pos)
        p_ch = CRIB_CHARS[pos_i]
        c_ch = inter_str[pos_i]
        if p_ch in v_idx and c_ch in v_idx:
            v_pairs.append((pos_i, int(v_counter[pos_i]), v_idx[c_ch], v_idx[p_ch]))
        elif p_ch in c_idx and c_ch in c_idx:
            c_pairs.append((pos_i, int(c_counter[pos_i]), c_idx[c_ch], c_idx[p_ch]))

    best_score = -1
    best_info: dict = {}

    def _best_for_pairs(
        pairs: list[tuple[int, int, int, int]], mod: int, p: int, mode: str, use_cnt: bool
    ) -> int:
        if not pairs:
            return 0
        buckets: dict[int, Counter[int]] = {}
        for pos_i, cnt_i, cv, pv in pairs:
            r = (cnt_i if use_cnt else pos_i) % p
            if mode == "vigenere":
                kv = (cv - pv) % mod
            elif mode == "beaufort":
                kv = (cv + pv) % mod
            else:
                kv = (pv - cv) % mod
            if r not in buckets:
                buckets[r] = Counter()
            buckets[r][kv] += 1
        return sum(cnt.most_common(1)[0][1] for cnt in buckets.values())

    for use_cnt in (False, True):
        for mode in MODES:
            for p in range(1, max_period + 1):
                sv = _best_for_pairs(v_pairs, mv, p, mode, use_cnt)
                sc = _best_for_pairs(c_pairs, mc, p, mode, use_cnt)
                tot = sv + sc
                if tot > best_score:
                    best_score = tot
                    best_info = {
                        "mode": mode,
                        "period": p,
                        "index_mode": "class_cnt" if use_cnt else "pos",
                        "v_match": sv,
                        "c_match": sc,
                        "v_class_ok": len(v_pairs),
                        "c_class_ok": len(c_pairs),
                    }
    return best_score, best_info


def run_part_a() -> dict:
    t0 = time.perf_counter()
    tested = 0

    best_sep_exact5 = (-1, {})
    best_sep_exact6 = (-1, {})
    best_sep_any5 = (-1, {})
    best_sep_any6 = (-1, {})
    perfect_sep_hits: list[dict] = []

    def _update_sep(
        s5: int, s6: int, a5: int, a6: int, meta: dict
    ) -> None:
        nonlocal best_sep_exact5, best_sep_exact6, best_sep_any5, best_sep_any6
        if s5 > best_sep_exact5[0]:
            best_sep_exact5 = (s5, {**meta, "sep": s5})
        if s6 > best_sep_exact6[0]:
            best_sep_exact6 = (s6, {**meta, "sep": s6})
        if a5 > best_sep_any5[0]:
            best_sep_any5 = (a5, {**meta, "sep": a5})
        if a6 > best_sep_any6[0]:
            best_sep_any6 = (a6, {**meta, "sep": a6})
        if s5 == 24 or s6 == 24 or a5 == 24 or a6 == 24:
            perfect_sep_hits.append(
                {**meta, "s5": s5, "s6": s6, "a5": a5, "a6": a6}
            )

    # --- A1.1: Raw K4, Caesar (0..25), Atbash, Affine (312 maps) ---
    coprime26 = [a for a in range(1, 26) if np.gcd(a, 26) == 1]  # 12 values
    for aname in ALPHABETS:
        ct_crib = CT_ARR[aname][CRIB_POSITIONS]  # (24,)
        aff_rows = []
        aff_meta = []
        for a in coprime26:
            for b in range(26):
                aff_rows.append((a * ct_crib + b) % 26)
                tag = (
                    "identity" if (a == 1 and b == 0)
                    else f"caesar({b})" if a == 1
                    else f"atbash_shift({b})" if a == 25
                    else f"affine({a},{b})"
                )
                aff_meta.append({"layer": tag, "alphabet": aname})
        batch = np.stack(aff_rows, axis=0)  # (312, 24)
        s5 = exact_vowel_sep_score_batch(batch, VOWEL_MASK_5[aname])
        s6 = exact_vowel_sep_score_batch(batch, VOWEL_MASK_6[aname])
        a5 = optimal_subset_sep_score_batch(batch, 5)
        a6 = optimal_subset_sep_score_batch(batch, 6)
        tested += len(aff_meta) * 4
        for i, meta in enumerate(aff_meta):
            _update_sep(int(s5[i]), int(s6[i]), int(a5[i]), int(a6[i]), meta)

    # --- A1.2: Kryptos-keyword Vigenere / Beaufort / Variant ---
    for aname, alpha in ALPHABETS.items():
        idx = ALPHA_IDX[aname]
        ct_crib = CT_ARR[aname][CRIB_POSITIONS]
        kw_rows = []
        kw_meta = []
        for kw in KRYPTOS_KEYWORDS:
            k_arr = np.array([idx[ch] for ch in kw], dtype=np.int16)
            k_at_crib = k_arr[CRIB_POSITIONS % len(kw)]
            for mode in MODES:
                if mode == "vigenere":
                    inter = (ct_crib - k_at_crib) % 26
                elif mode == "beaufort":
                    inter = (k_at_crib - ct_crib) % 26
                else:
                    inter = (ct_crib + k_at_crib) % 26
                kw_rows.append(inter)
                kw_meta.append({"layer": f"kw:{kw}:{mode}", "alphabet": aname})
        batch = np.stack(kw_rows, axis=0)
        s5 = exact_vowel_sep_score_batch(batch, VOWEL_MASK_5[aname])
        s6 = exact_vowel_sep_score_batch(batch, VOWEL_MASK_6[aname])
        a5 = optimal_subset_sep_score_batch(batch, 5)
        a6 = optimal_subset_sep_score_batch(batch, 6)
        tested += len(kw_meta) * 4
        for i, meta in enumerate(kw_meta):
            _update_sep(int(s5[i]), int(s6[i]), int(a5[i]), int(a6[i]), meta)

    # --- A1.3: Exhaustive Periodic Vigenere/Beaufort/Variant (p = 1..15) ---
    # Exact global optimum over ALL 26^p keys for AEIOU (V5) and AEIOUY (V6)
    periodic_sep_summary: dict[tuple[str, str, int], tuple[int, int]] = {}
    periodic_p5_followup: list[dict] = []
    shifts = np.arange(26, dtype=np.int16)[:, None]  # (26, 1)
    for aname, alpha in ALPHABETS.items():
        ct_crib = CT_ARR[aname][CRIB_POSITIONS]
        ct_full = CT_ARR[aname]
        vm5 = VOWEL_MASK_5[aname]
        vm6 = VOWEL_MASK_6[aname]
        for mode in MODES:
            # Precompute 26 x 24 boolean match matrices for V5 and V6
            if mode == "vigenere":
                inter_all = (ct_crib[None, :] - shifts) % 26
            elif mode == "beaufort":
                inter_all = (shifts - ct_crib[None, :]) % 26
            else:
                inter_all = (ct_crib[None, :] + shifts) % 26
            m5 = (vm5[inter_all] == CRIB_IS_VOWEL[None, :]).astype(np.int16)
            m6 = (vm6[inter_all] == CRIB_IS_VOWEL[None, :]).astype(np.int16)
            for p in range(1, 16):
                opt5 = 0
                opt6 = 0
                best_k6: list[int] = []
                for r in range(p):
                    idxs = np.where(CRIB_POSITIONS % p == r)[0]
                    if len(idxs) == 0:
                        best_k6.append(0)
                        continue
                    s5_r = m5[:, idxs].sum(axis=1)
                    s6_r = m6[:, idxs].sum(axis=1)
                    opt5 += int(s5_r.max())
                    opt6 += int(s6_r.max())
                    best_k6.append(int(s6_r.argmax()))
                periodic_sep_summary[(aname, mode, p)] = (opt5, opt6)
                tested += 26 * p * 2
                # Follow up any p <= 8 hitting 24/24 on V6 by checking Sixes & Twenties crib score
                if p <= 8 and opt6 == TOTAL_CRIBS:
                    k_arr = np.array(best_k6, dtype=np.int16)[np.arange(N_K4) % p]
                    if mode == "vigenere":
                        inter_full = (ct_full - k_arr) % 26
                    elif mode == "beaufort":
                        inter_full = (k_arr - ct_full) % 26
                    else:
                        inter_full = (ct_full + k_arr) % 26
                    inter_str = "".join(alpha[int(v)] for v in inter_full)
                    sc_st, info_st = score_sixes_twenties_cribs(
                        inter_str, "AEIOUY", "BCDFGHJKLMNPQRSTVWXZ", max_period=8
                    )
                    sc_st1, _ = score_sixes_twenties_cribs(
                        inter_str, "AEIOUY", "BCDFGHJKLMNPQRSTVWXZ", max_period=1
                    )
                    periodic_p5_followup.append(
                        {
                            "alphabet": aname,
                            "mode": mode,
                            "period": p,
                            "key": "".join(alpha[k] for k in best_k6),
                            "ioc": index_of_coincidence(inter_str),
                            "st_p1": sc_st1,
                            "st_p8": sc_st,
                            "st_info": info_st,
                        }
                    )

    # --- A1.4: Columnar Transposition (w = 2..7, forward & inverse) ---
    col_best_s5 = (-1, {})
    col_best_s6 = (-1, {})
    col_best_a5 = (-1, {})
    col_best_a6 = (-1, {})
    col_perfect: list[dict] = []
    ct_std = CT_ARR["STD"]
    vm5_std = VOWEL_MASK_5["STD"]
    vm6_std = VOWEL_MASK_6["STD"]

    for w in range(2, 8):
        enc, dec, names = build_columnar_perms(w)
        for dir_name, perm_mat in (("col_dec", dec), ("col_enc", enc)):
            crib_vals = ct_std[perm_mat[:, CRIB_POSITIONS]]  # (w!, 24)
            s5 = exact_vowel_sep_score_batch(crib_vals, vm5_std)
            s6 = exact_vowel_sep_score_batch(crib_vals, vm6_std)
            a5 = optimal_subset_sep_score_batch(crib_vals, 5)
            a6 = optimal_subset_sep_score_batch(crib_vals, 6)
            tested += len(names) * 4

            for arr, best_ref, label in (
                (s5, "s5", "exact_V5"),
                (s6, "s6", "exact_V6"),
                (a5, "a5", "any_5_21"),
                (a6, "a6", "any_6_20"),
            ):
                mx = int(arr.max())
                bi = int(arr.argmax())
                info = {"layer": f"{dir_name}:{names[bi]}", "sep": mx, "kind": label}
                if best_ref == "s5" and mx > col_best_s5[0]:
                    col_best_s5 = (mx, info)
                elif best_ref == "s6" and mx > col_best_s6[0]:
                    col_best_s6 = (mx, info)
                elif best_ref == "a5" and mx > col_best_a5[0]:
                    col_best_a5 = (mx, info)
                elif best_ref == "a6" and mx > col_best_a6[0]:
                    col_best_a6 = (mx, info)
                if mx == 24:
                    for hit_i in np.where(arr == 24)[0]:
                        col_perfect.append(
                            {
                                "layer": f"{dir_name}:{names[int(hit_i)]}",
                                "kind": label,
                                "perm": perm_mat[int(hit_i)],
                            }
                        )

    # --- A2: Direct & Outer-Layered Sixes & Twenties Substitution ---
    st_splits = [
        ("STD_6_20", "AEIOUY", "BCDFGHJKLMNPQRSTVWXZ"),
        ("STD_5_21", "AEIOU", "BCDFGHJKLMNPQRSTVWXYZ"),
        ("KRY_6_20", "".join(c for c in KRYPTOS_ALPHABET if c in VOWELS_6),
                     "".join(c for c in KRYPTOS_ALPHABET if c not in VOWELS_6)),
        ("KRY_5_21", "".join(c for c in KRYPTOS_ALPHABET if c in VOWELS_5),
                     "".join(c for c in KRYPTOS_ALPHABET if c not in VOWELS_5)),
    ]

    # Candidate outer peels for A2: raw + all 26 Caesar (STD & KRYPTOS) +
    # Atbash (STD & KRYPTOS) + Kryptos keywords (Vig/Beau/Var) + any col_perfect
    outer_candidates: list[tuple[str, str]] = [("raw", K4_CIPHERTEXT)]
    for aname, alpha in ALPHABETS.items():
        ct_a = CT_ARR[aname]
        for sh in range(1, 26):
            outer_candidates.append(
                (f"caesar({aname},{sh})", "".join(alpha[(v - sh) % 26] for v in ct_a))
            )
        outer_candidates.append(
            (f"atbash({aname})", "".join(alpha[(25 - v) % 26] for v in ct_a))
        )
        idx = ALPHA_IDX[aname]
        for kw in KRYPTOS_KEYWORDS[:20]:
            k_arr = [idx[ch] for ch in kw]
            for mode in MODES:
                if mode == "vigenere":
                    s = "".join(alpha[(ct_a[i] - k_arr[i % len(kw)]) % 26] for i in range(N_K4))
                elif mode == "beaufort":
                    s = "".join(alpha[(k_arr[i % len(kw)] - ct_a[i]) % 26] for i in range(N_K4))
                else:
                    s = "".join(alpha[(ct_a[i] + k_arr[i % len(kw)]) % 26] for i in range(N_K4))
                outer_candidates.append((f"kw({aname},{kw},{mode})", s))

    for hit in col_perfect[:20]:
        perm = hit["perm"]
        s = "".join(K4_CIPHERTEXT[int(j)] for j in perm)
        outer_candidates.append((hit["layer"], s))

    best_st_direct_crib = -1
    best_st_direct_info: dict = {}
    best_st_crib = -1
    best_st_info: dict = {}
    best_st_p1_crib = -1
    best_st_p1_info: dict = {}

    for oname, inter_str in outer_candidates:
        for sname, va, ca in st_splits:
            sc, info = score_sixes_twenties_cribs(inter_str, va, ca, max_period=8)
            tested += 2 * 3 * 8  # index_modes * cipher_modes * periods
            if oname == "raw" and sc > best_st_direct_crib:
                best_st_direct_crib = sc
                best_st_direct_info = {"outer": oname, "split": sname, "score": sc, **info}
            if sc > best_st_crib:
                best_st_crib = sc
                best_st_info = {
                    "outer": oname,
                    "split": sname,
                    "score": sc,
                    "inter_ioc": index_of_coincidence(inter_str),
                    **info,
                }
            # Also track pure Caesar (p=1)
            sc1, info1 = score_sixes_twenties_cribs(inter_str, va, ca, max_period=1)
            if sc1 > best_st_p1_crib:
                best_st_p1_crib = sc1
                best_st_p1_info = {"outer": oname, "split": sname, "score": sc1, **info1}

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "best_sep_exact5": best_sep_exact5,
        "best_sep_exact6": best_sep_exact6,
        "best_sep_any5": best_sep_any5,
        "best_sep_any6": best_sep_any6,
        "perfect_sep_hits": perfect_sep_hits,
        "periodic_sep_summary": periodic_sep_summary,
        "periodic_p5_followup": periodic_p5_followup,
        "col_best_s5": col_best_s5,
        "col_best_s6": col_best_s6,
        "col_best_a5": col_best_a5,
        "col_best_a6": col_best_a6,
        "col_perfect_count": len(col_perfect),
        "best_st_direct_crib": best_st_direct_crib,
        "best_st_direct_info": best_st_direct_info,
        "best_st_crib": best_st_crib,
        "best_st_info": best_st_info,
        "best_st_p1_crib": best_st_p1_crib,
        "best_st_p1_info": best_st_p1_info,
        "elapsed": elapsed,
    }


# =============================================================================
# PART B: TERNARY BITPLANE (3-TRIT) INDEPENDENT SHIFTS
# =============================================================================

def to_trits(vals: np.ndarray) -> np.ndarray:
    """Convert integer array in 0..26 to shape (..., 3) of trits (t0, t1, t2)
    where val = t0 + 3*t1 + 9*t2.
    """
    t0 = vals % 3
    t1 = (vals // 3) % 3
    t2 = (vals // 9) % 3
    return np.stack([t0, t1, t2], axis=-1).astype(np.int8)


def from_trits(trits: np.ndarray) -> np.ndarray:
    """Convert shape (..., 3) trits back to integer in 0..26."""
    return (trits[..., 0] + 3 * trits[..., 1] + 9 * trits[..., 2]).astype(np.int16)


def score_periodic_trit_plane(key_trits: np.ndarray, period: int) -> int:
    """Exact max crib matches (out of 24) for a single trit plane (len 24) at `period`."""
    tot = 0
    for idxs in FIXED_BUCKETS[period]:
        sub = key_trits[idxs]
        # Values are in {0, 1, 2}
        c0 = int(np.sum(sub == 0))
        c1 = int(np.sum(sub == 1))
        c2 = int(np.sum(sub == 2))
        tot += max(c0, c1, c2)
    return tot


def score_periodic_3trit_joint(key_3trit: np.ndarray, period: int) -> tuple[int, np.ndarray]:
    """Exact max simultaneous 3-trit crib matches (out of 24) when all 3 planes
    share `period`. Returns (score, best_key_per_residue[period, 3]).
    """
    # Map (k0, k1, k2) to integer 0..26
    k_int = from_trits(key_3trit)  # (24,)
    best_key = np.zeros((period, 3), dtype=np.int8)
    tot = 0
    for r in range(period):
        idxs = np.where(CRIB_POSITIONS % period == r)[0]
        if len(idxs) == 0:
            continue
        vals = k_int[idxs]
        counts = np.bincount(vals, minlength=27)
        best_v = int(counts.argmax())
        tot += int(counts[best_v])
        best_key[r] = [best_v % 3, (best_v // 3) % 3, (best_v // 9) % 3]
    return tot, best_key


def run_part_b() -> dict:
    t0 = time.perf_counter()
    tested = 0

    # 4 ternary encodings: (STD, KRYPTOS) x (offset 0: 0..25/#=26, offset 1: 1..26/#=0)
    encodings: list[tuple[str, str, int, np.ndarray, np.ndarray]] = []
    for aname, alpha in ALPHABETS.items():
        for offset in (0, 1):
            ct_t = to_trits(CT_ARR[aname] + offset)         # (97, 3)
            pt_t = to_trits(PT_CRIB_ARR[aname] + offset)    # (24, 3)
            encodings.append((f"{aname}+off{offset}", alpha, offset, ct_t, pt_t))

    # --- B1: Periodic Shifts mod 3 (p = 1..15) ---
    # Modes mod 3: "vig" (k = (c - p) % 3), "beau" (k = (c + p) % 3)
    # Note: Variant (p - c) % 3 is -(c - p) % 3, equivalent up to key negation.
    b1_joint_best = (-1, {})
    b1_joint_p7_best = (-1, {})
    b1_plane_24_periods: list[dict] = []
    b1_indep_24_hits: list[dict] = []
    b1_joint_24_hits: list[dict] = []

    for ename, alpha, offset, ct_t, pt_t in encodings:
        c_crib = ct_t[CRIB_POSITIONS]  # (24, 3)
        for mname, k_trits in (
            ("vig_mod3", (c_crib - pt_t) % 3),
            ("beau_mod3", (c_crib + pt_t) % 3),
        ):
            # Per-plane consistency for p = 1..15
            plane_24: list[list[int]] = [[], [], []]
            for j in range(3):
                for p in range(1, 16):
                    sc = score_periodic_trit_plane(k_trits[:, j], p)
                    tested += 1
                    if sc == TOTAL_CRIBS:
                        plane_24[j].append(p)
            b1_plane_24_periods.append(
                {"enc": ename, "mode": mname, "t0_p24": plane_24[0], "t1_p24": plane_24[1], "t2_p24": plane_24[2]}
            )
            # Independent (p0, p1, p2) achieving 24/24 simultaneously
            for p0 in plane_24[0]:
                for p1 in plane_24[1]:
                    for p2 in plane_24[2]:
                        b1_indep_24_hits.append(
                            {"enc": ename, "mode": mname, "periods": (p0, p1, p2)}
                        )

            # Shared-period exact joint 24-crib score for p = 1..15
            for p in range(1, 16):
                sc, best_key = score_periodic_3trit_joint(k_trits, p)
                tested += 1
                info = {"enc": ename, "mode": mname, "period": p, "score": sc}
                if sc > b1_joint_best[0]:
                    b1_joint_best = (sc, info)
                if p <= 7 and sc > b1_joint_p7_best[0]:
                    b1_joint_p7_best = (sc, info)
                if sc == TOTAL_CRIBS:
                    # Decrypt full 97 chars using best_key and check validity + IoC
                    k_full = best_key[np.arange(N_K4) % p]
                    if mname == "vig_mod3":
                        p_full_t = (ct_t - k_full) % 3
                    else:
                        p_full_t = (k_full - ct_t) % 3
                    p_vals = from_trits(p_full_t) - offset
                    n_invalid = int(np.sum((p_vals < 0) | (p_vals >= 26)))
                    pt_str = "".join(alpha[v] if 0 <= v < 26 else "#" for v in p_vals)
                    ioc_v = index_of_coincidence(pt_str)
                    b1_joint_24_hits.append(
                        {**info, "ioc": ioc_v, "n_hash": n_invalid, "pt_preview": pt_str[:40]}
                    )

    # --- B2: Autokey mod 3 (lag = 1..14, highlighting lag = 7) ---
    b2_ct_best = (-1, {})
    b2_ct_lag7_best = (-1, {})
    b2_ct_plane_best = (-1, {})
    b2_pt_best = (-1.0, {})  # ratio, info
    b2_pt_lag7_best = (-1, {})

    for ename, alpha, offset, ct_t, pt_t in encodings:
        c_crib = ct_t[CRIB_POSITIONS]  # (24, 3)

        # B2.1: Ciphertext-Autokey mod 3 (same-plane & cross-plane, signs +-1, offset b in {0,1,2})
        # Model: c_j[i] = (s_p * p_j[i] + s_k * c_m[i - L] + b_j) mod 3
        # => b_j = (c_j[i] - s_p * p_j[i] - s_k * c_m[i - L]) mod 3 must be constant!
        for lag in range(1, 15):
            c_prev = ct_t[CRIB_POSITIONS - lag]  # (24, 3)
            for s_p in (1, 2):       # +1 or -1 mod 3
                for s_k in (1, 2):   # +1 or -1 mod 3
                    # Same-plane joint 3-trit score (choose optimal b in {0,1,2}^3)
                    b_vec = (c_crib - s_p * pt_t - s_k * c_prev) % 3  # (24, 3)
                    b_int = from_trits(b_vec)
                    counts = np.bincount(b_int, minlength=27)
                    best_b = int(counts.argmax())
                    sc_joint = int(counts[best_b])
                    tested += 27
                    info = {
                        "enc": ename, "lag": lag, "s_p": s_p, "s_k": s_k,
                        "b": (best_b % 3, (best_b // 3) % 3, (best_b // 9) % 3),
                        "score": sc_joint,
                    }
                    if sc_joint > b2_ct_best[0]:
                        b2_ct_best = (sc_joint, info)
                    if lag == 7 and sc_joint > b2_ct_lag7_best[0]:
                        b2_ct_lag7_best = (sc_joint, info)

                    # Cross-plane single-plane score
                    for j in range(3):
                        for m in range(3):
                            bj = (c_crib[:, j] - s_p * pt_t[:, j] - s_k * c_prev[:, m]) % 3
                            mx_j = max(int(np.sum(bj == 0)), int(np.sum(bj == 1)), int(np.sum(bj == 2)))
                            tested += 3
                            if mx_j > b2_ct_plane_best[0]:
                                b2_ct_plane_best = (
                                    mx_j,
                                    {"enc": ename, "lag": lag, "plane": j, "src_plane": m,
                                     "s_p": s_p, "s_k": s_k, "score": mx_j},
                                )

        # B2.2: Plaintext-Autokey mod 3 (overlapping crib pairs (i-L, i))
        crib_pos_to_idx = {int(p): idx for idx, p in enumerate(CRIB_POSITIONS)}
        for lag in range(1, 13):
            pairs = [
                (crib_pos_to_idx[int(p) - lag], idx)
                for idx, p in enumerate(CRIB_POSITIONS)
                if (int(p) - lag) in crib_pos_to_idx
            ]
            if not pairs:
                continue
            prev_idxs = np.array([a for a, _ in pairs], dtype=np.int32)
            curr_idxs = np.array([b for _, b in pairs], dtype=np.int32)
            n_pairs = len(pairs)
            c_curr = c_crib[curr_idxs]
            p_curr = pt_t[curr_idxs]
            p_prev = pt_t[prev_idxs]
            for s_p in (1, 2):
                for s_k in (1, 2):
                    b_vec = (c_curr - s_p * p_curr - s_k * p_prev) % 3
                    b_int = from_trits(b_vec)
                    counts = np.bincount(b_int, minlength=27)
                    sc_p = int(counts.max())
                    tested += 27
                    ratio = sc_p / n_pairs
                    info = {
                        "enc": ename, "lag": lag, "s_p": s_p, "s_k": s_k,
                        "matched": sc_p, "n_pairs": n_pairs, "ratio": ratio,
                    }
                    if n_pairs >= 4 and (ratio, sc_p) > (b2_pt_best[0], b2_pt_best[1].get("matched", -1)):
                        b2_pt_best = (ratio, info)
                    if lag == 7 and sc_p > b2_pt_lag7_best[0]:
                        b2_pt_lag7_best = (sc_p, info)

    # --- B3: Linear Combinations mod 3 (M*t_p + b, periodic b, and linear autokey) ---
    # All 26 non-zero row vectors m_j in Z_3^3 \ {0}
    all_rows_3 = np.array(
        [[a, b, c] for a in range(3) for b in range(3) for c in range(3) if (a or b or c)],
        dtype=np.int8,
    )  # (26, 3)

    b3_static_plane_best = (-1, {})
    b3_periodic_plane_24: list[dict] = []
    b3_periodic_full_24_min_p: dict[str, int | None] = {}

    for ename, alpha, offset, ct_t, pt_t in encodings:
        c_crib = ct_t[CRIB_POSITIONS]  # (24, 3)
        # m_dot_p[r, i] = (all_rows_3[r] . pt_t[i]) % 3 -> shape (26, 24)
        m_dot_p = (all_rows_3 @ pt_t.T) % 3  # (26, 24)

        # For each plane j and each period p = 1..15, find max score over all 26 row vectors
        min_p_all3: int | None = None
        for p in range(1, 16):
            plane_rows_24: list[list[int]] = [[], [], []]
            for j in range(3):
                # residual[r, i] = (c_crib[i, j] - m_dot_p[r, i]) % 3
                res = (c_crib[:, j][None, :] - m_dot_p) % 3  # (26, 24)
                # Score each of the 26 row vectors at period p
                scores = np.zeros(26, dtype=np.int16)
                for idxs in FIXED_BUCKETS[p]:
                    sub = res[:, idxs]
                    c0 = (sub == 0).sum(axis=1)
                    c1 = (sub == 1).sum(axis=1)
                    c2 = (sub == 2).sum(axis=1)
                    scores += np.maximum(np.maximum(c0, c1), c2).astype(np.int16)
                tested += 26
                mx = int(scores.max())
                if p == 1 and mx > b3_static_plane_best[0]:
                    bi = int(scores.argmax())
                    b3_static_plane_best = (
                        mx,
                        {"enc": ename, "plane": j, "row": tuple(int(x) for x in all_rows_3[bi]), "score": mx},
                    )
                if mx == TOTAL_CRIBS:
                    for r_idx in np.where(scores == TOTAL_CRIBS)[0]:
                        plane_rows_24[j].append(int(r_idx))
            # Check if there exist 3 linearly independent rows (det != 0 mod 3) achieving 24/24
            if all(len(lst) > 0 for lst in plane_rows_24):
                found_inv = False
                for r0 in plane_rows_24[0]:
                    for r1 in plane_rows_24[1]:
                        for r2 in plane_rows_24[2]:
                            mat = np.stack([all_rows_3[r0], all_rows_3[r1], all_rows_3[r2]], axis=0)
                            det = int(round(np.linalg.det(mat))) % 3
                            if det != 0:
                                found_inv = True
                                break
                        if found_inv:
                            break
                    if found_inv:
                        break
                if found_inv:
                    if min_p_all3 is None:
                        min_p_all3 = p
                    b3_periodic_plane_24.append(
                        {"enc": ename, "period": p, "counts": tuple(len(x) for x in plane_rows_24)}
                    )
        b3_periodic_full_24_min_p[ename] = min_p_all3

    # B3.2: Linear CT-Autokey mod 3: t_c[i, j] = (m_j . t_p[i] + n_j . t_c[i-L] + b_j) mod 3
    # All 26 * 26 = 676 non-zero (m_j, n_j) pairs (plus b_j in 0..2 => 2,028 per plane)
    b3_lin_ct_best = (-1, {})
    b3_lin_ct_lag7_best = (-1, {})
    b3_lin_ct_24_hits: list[dict] = []

    for ename, alpha, offset, ct_t, pt_t in encodings:
        c_crib = ct_t[CRIB_POSITIONS]  # (24, 3)
        m_dot_p = (all_rows_3 @ pt_t.T) % 3  # (26, 24)
        for lag in range(1, 15):
            c_prev = ct_t[CRIB_POSITIONS - lag]  # (24, 3)
            n_dot_c = (all_rows_3 @ c_prev.T) % 3  # (26, 24)
            # Combine (26, 26, 24) -> (676, 24)
            comb = (m_dot_p[:, None, :] + n_dot_c[None, :, :]).reshape(676, TOTAL_CRIBS) % 3
            for j in range(3):
                res = (c_crib[:, j][None, :] - comb) % 3  # (676, 24)
                c0 = (res == 0).sum(axis=1)
                c1 = (res == 1).sum(axis=1)
                c2 = (res == 2).sum(axis=1)
                sc = np.maximum(np.maximum(c0, c1), c2)
                tested += 676 * 3
                mx = int(sc.max())
                if mx > b3_lin_ct_best[0]:
                    bi = int(sc.argmax())
                    mi, ni = divmod(bi, 26)
                    b3_lin_ct_best = (
                        mx,
                        {"enc": ename, "lag": lag, "plane": j,
                         "m_row": tuple(int(x) for x in all_rows_3[mi]),
                         "n_row": tuple(int(x) for x in all_rows_3[ni]),
                         "score": mx},
                    )
                if lag == 7 and mx > b3_lin_ct_lag7_best[0]:
                    bi = int(sc.argmax())
                    mi, ni = divmod(bi, 26)
                    b3_lin_ct_lag7_best = (
                        mx,
                        {"enc": ename, "lag": lag, "plane": j,
                         "m_row": tuple(int(x) for x in all_rows_3[mi]),
                         "n_row": tuple(int(x) for x in all_rows_3[ni]),
                         "score": mx},
                    )
                if mx == TOTAL_CRIBS:
                    b3_lin_ct_24_hits.append(
                        {"enc": ename, "lag": lag, "plane": j, "count": int(np.sum(sc == TOTAL_CRIBS))}
                    )

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "b1_joint_best": b1_joint_best,
        "b1_joint_p7_best": b1_joint_p7_best,
        "b1_plane_24_periods": b1_plane_24_periods,
        "b1_indep_24_hits": b1_indep_24_hits,
        "b1_joint_24_hits": b1_joint_24_hits,
        "b2_ct_best": b2_ct_best,
        "b2_ct_lag7_best": b2_ct_lag7_best,
        "b2_ct_plane_best": b2_ct_plane_best,
        "b2_pt_best": b2_pt_best,
        "b2_pt_lag7_best": b2_pt_lag7_best,
        "b3_static_plane_best": b3_static_plane_best,
        "b3_periodic_full_24_min_p": b3_periodic_full_24_min_p,
        "b3_periodic_plane_24_count": len(b3_periodic_plane_24),
        "b3_lin_ct_best": b3_lin_ct_best,
        "b3_lin_ct_lag7_best": b3_lin_ct_lag7_best,
        "b3_lin_ct_24_hits": b3_lin_ct_24_hits,
        "elapsed": elapsed,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Experiment H19: Vowel-Consonant Separation (Sixes & Twenties) &")
    print("                Ternary Bitplane (3-Trit) Independent Shifts")
    print("=" * 78)
    print(f"K4 baseline IoC: {index_of_coincidence(K4_CIPHERTEXT):.6f}")
    crib_ct = "".join(K4_CIPHERTEXT[int(p)] for p in CRIB_POSITIONS)
    crib_pt = "".join(CRIB_CHARS[int(p)] for p in CRIB_POSITIONS)
    print(f"Crib PT (24): {crib_pt}  (vowels={int(CRIB_IS_VOWEL.sum())}, cons={int((~CRIB_IS_VOWEL).sum())})")
    print(f"Crib CT (24): {crib_ct}  (AEIOU={sum(c in VOWELS_5 for c in crib_ct)}, AEIOUY={sum(c in VOWELS_6 for c in crib_ct)})")
    print()

    res_a = run_part_a()
    print("--- PART A: Vowel-Consonant Separation Masking (Sixes & Twenties) ---")
    print(f"Tested configs (Part A): {res_a['tested']:,}  ({res_a['elapsed']:.2f}s)")
    print(f"A1 Outer (Caesar/Atbash/Affine/Kryptos-KW) Separation Invariant (max /24):")
    print(f"  Exact AEIOU  (5/21): {res_a['best_sep_exact5'][0]}/24  {res_a['best_sep_exact5'][1]}")
    print(f"  Exact AEIOUY (6/20): {res_a['best_sep_exact6'][0]}/24  {res_a['best_sep_exact6'][1]}")
    print(f"  Any disjoint (5/21): {res_a['best_sep_any5'][0]}/24  {res_a['best_sep_any5'][1]}")
    print(f"  Any disjoint (6/20): {res_a['best_sep_any6'][0]}/24  {res_a['best_sep_any6'][1]}")
    print(f"  Perfect 24/24 separation hits: {len(res_a['perfect_sep_hits'])}")
    print("A1.3 Exhaustive Periodic Vig/Beau/Var (p=1..15) max exact AEIOU / AEIOUY sep:")
    for p in range(1, 16):
        m5 = max(v[0] for (a, m, pp), v in res_a["periodic_sep_summary"].items() if pp == p)
        m6 = max(v[1] for (a, m, pp), v in res_a["periodic_sep_summary"].items() if pp == p)
        if p <= 10 or m5 == 24 or m6 == 24:
            print(f"  p={p:2d}: max_AEIOU={m5:2d}/24, max_AEIOUY={m6:2d}/24")
    print("A1.3b Follow-up on p<=8 exact AEIOUY 24/24 periodic peels (Sixes & Twenties check):")
    for f in res_a["periodic_p5_followup"]:
        print(f"  {f['alphabet']} {f['mode']} p={f['period']} key={f['key']} IoC={f['ioc']:.4f} ST(p=1)={f['st_p1']}/24 ST(p<=8)={f['st_p8']}/24")
    print("A1.4 Columnar Transposition (w=2..7, fwd & inv) Separation Invariant:")
    print(f"  Exact AEIOU  (5/21): {res_a['col_best_s5'][0]}/24  {res_a['col_best_s5'][1]}")
    print(f"  Exact AEIOUY (6/20): {res_a['col_best_s6'][0]}/24  {res_a['col_best_s6'][1]}")
    print(f"  Any disjoint (5/21): {res_a['col_best_a5'][0]}/24  {res_a['col_best_a5'][1]}")
    print(f"  Any disjoint (6/20): {res_a['col_best_a6'][0]}/24  {res_a['col_best_a6'][1]}")
    print(f"  Columnar 24/24 separation hits: {res_a['col_perfect_count']}")
    print("A2 Direct & Outer-Layered Sixes & Twenties Crib Match:")
    print(f"  Direct raw (p=1..8): {res_a['best_st_direct_crib']}/24  {res_a['best_st_direct_info']}")
    print(f"  Outer + Caesar(p=1): {res_a['best_st_p1_crib']}/24  {res_a['best_st_p1_info']}")
    print(f"  Outer + Vig(p=1..8): {res_a['best_st_crib']}/24  {res_a['best_st_info']}")
    print()

    res_b = run_part_b()
    print("--- PART B: Ternary Bitplane (3-Trit) Independent Shifts ---")
    print(f"Tested configs (Part B): {res_b['tested']:,}  ({res_b['elapsed']:.2f}s)")
    print("B1 Periodic Shift mod 3 (p=1..15):")
    print(f"  Joint 3-trit best (p=1..15): {res_b['b1_joint_best'][0]}/24  {res_b['b1_joint_best'][1]}")
    print(f"  Joint 3-trit best (p=1..7):  {res_b['b1_joint_p7_best'][0]}/24  {res_b['b1_joint_p7_best'][1]}")
    print(f"  Joint 24/24 hits:            {len(res_b['b1_joint_24_hits'])}")
    for h in res_b["b1_joint_24_hits"][:5]:
        print(f"    -> {h}")
    print(f"  Independent (p0,p1,p2) 24/24 hits: {len(res_b['b1_indep_24_hits'])}")
    for row in res_b["b1_plane_24_periods"]:
        if row["t0_p24"] or row["t1_p24"] or row["t2_p24"]:
            print(f"    {row['enc']} {row['mode']}: t0={row['t0_p24']}, t1={row['t1_p24']}, t2={row['t2_p24']}")
    print("B2 Autokey mod 3 (lag=1..14):")
    print(f"  CT-Autokey joint best (all lags): {res_b['b2_ct_best'][0]}/24  {res_b['b2_ct_best'][1]}")
    print(f"  CT-Autokey joint best (lag=7):    {res_b['b2_ct_lag7_best'][0]}/24  {res_b['b2_ct_lag7_best'][1]}")
    print(f"  CT-Autokey single-plane best:     {res_b['b2_ct_plane_best'][0]}/24  {res_b['b2_ct_plane_best'][1]}")
    print(f"  PT-Autokey best ratio:            {res_b['b2_pt_best'][1]}")
    print(f"  PT-Autokey lag=7 best (of 10):    {res_b['b2_pt_lag7_best'][0]}/10  {res_b['b2_pt_lag7_best'][1]}")
    print("B3 Linear Combination mod 3 (M*t + b, periodic b, linear CT-autokey):")
    print(f"  Static M*t_p+b single-plane best: {res_b['b3_static_plane_best'][0]}/24  {res_b['b3_static_plane_best'][1]}")
    print(f"  Periodic M*t_p+b[i%p] min p for 24/24 invertible M: {res_b['b3_periodic_full_24_min_p']}")
    print(f"  Linear CT-autokey M*t_p+N*t_c[i-L]+b single-plane best: {res_b['b3_lin_ct_best'][0]}/24  {res_b['b3_lin_ct_best'][1]}")
    print(f"  Linear CT-autokey lag=7 single-plane best:              {res_b['b3_lin_ct_lag7_best'][0]}/24  {res_b['b3_lin_ct_lag7_best'][1]}")
    print(f"  Linear CT-autokey 24/24 plane hits:                     {len(res_b['b3_lin_ct_24_hits'])}")

    total_tested = res_a["tested"] + res_b["tested"]
    total_time = time.perf_counter() - t_start
    print()
    print("=" * 78)
    print(f"TOTAL TESTED: {total_tested:,}  |  TOTAL TIME: {total_time:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
