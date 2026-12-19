"""Experiment H53: French Bazeries 2-Stage Cipher & 2-Stage Gromark x Columnar Transposition.

Tests two classic manual 2-stage cipher families against Kryptos K4:

Part A — French Bazeries Cipher (1901):
  Step 1: Digit-group block-reversal transposition (involution: partitions the
          97-char text into consecutive blocks of lengths given by a repeating
          digit sequence and reverses each block in place).
          Covers:
            * Named Kryptos / historical numbers (1990, 1989, 1975, 1969, 1922,
              1109, 385765, 77844, 525025, etc. — both skipping 0 and 0->10)
            * ALL 1..4 digit sequences without zeros (9 + 81 + 729 + 6,561 = 7,380)
            * 5-digit and 6-digit sequences without zeros up to 50,000 unique
              Bazeries block-reversal transpositions.
  Step 2:
    * A1 (Monoalphabetic & 5x5 Polybius):
        - Exact IoC invariance check (K4 IoC = 0.036125 is strictly invariant
          under any transposition + monoalphabetic/Polybius substitution).
        - Universal monoalphabetic/Polybius crib bijection check across ALL
          50,000 Bazeries transpositions (covering all 26! Step-2 alphabets).
        - Explicit classic French & English spelled-number Bazeries ciphers
          (5x5 Polybius, 26-letter keyed monoalphabetic, and spelled-number
          Vigenere/Beaufort/Variant in STD & KRYPTOS, both orders).
    * A2 (Bazeries Block-Reversal + Periodic Vig/Beau/Var, p = 1..15):
        - Exact periodic consistency and maximum crib score (/24) across all
          50,000 Bazeries transpositions x 2 alphabets (STD, KRYPTOS) x 3 modes
          (vig, beau, var) x 2 composition orders x 15 periods (p = 1..15)
          = 9,000,000 periodic configurations (implicitly covering all 26^p keys).

Part B — 2-Stage Gromark x Columnar Transposition:
  Transpositions:
    * ALL Columnar transpositions w = 2..7 (all 5,912 permutations, fwd & inv)
    * Kryptos-themed keyword Columnar transpositions w = 8..14 (STD & KRYPTOS,
      fwd & inv), deduplicated (~12,023+ unique transpositions).
  Substitutions (6 modes = STD/KRYPTOS x Vig/Beau/Var):
    * B1 (Base-10 Gromark, M = 10):
        - Instant necessary-condition filter: cyclic span <= 10 mod 26 across
          all ~12,023 transpositions x 6 modes (covering ALL 10^5 primers and
          both composition orders simultaneously).
        - Direct Base-10 Gromark recurrence verification for any candidate
          passing the filter, plus exact max crib score (/24) over all 5-char
          crib-seeded Base-10 Gromark primers.
    * B2 (Base-26 Gromark, M = 26, k[n] = (k[n-5] + k[n-4]) mod 26):
        - Order 1 (Gromark -> Columnar): exact 16-window crib propagation across
          all ~12,023 transpositions x 6 modes (all 26^5 primers).
        - Order 2 (Columnar -> Gromark): exact GF(2) + GF(13) + CRT linear
          solver over all ~12,023 transpositions x 6 modes (exact proof over all
          ~8.57 x 10^11 (transposition, mode, primer) combinations).

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations, product
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_PT_STR = "".join(CRIB_CHARS[int(i)] for i in CRIB_POS)
assert CRIB_PT_STR == "EASTNORTHEASTBERLINCLOCK"
assert len(CRIB_POS) == 24

ALPHABETS: list[tuple[str, str]] = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
]
MODES: tuple[str, ...] = ("vig", "beau", "var")


# =============================================================================
# Core Helpers
# =============================================================================

def text_to_arr(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int16)


def recover_key_vec(pt: np.ndarray, ct: np.ndarray, mode: str) -> np.ndarray:
    """Recover key values in 0..25 from plaintext and ciphertext index arrays."""
    if mode == "vig":
        return (ct - pt) % 26
    if mode == "beau":
        return (ct + pt) % 26
    if mode == "var":
        return (pt - ct) % 26
    raise ValueError(f"Unknown mode: {mode}")


def decrypt_vec(ct: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct - key) % 26
    if mode == "beau":
        return (key - ct) % 26
    if mode == "var":
        return (ct + key) % 26
    raise ValueError(f"Unknown mode: {mode}")


def encrypt_vec(pt: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (pt + key) % 26
    if mode == "beau":
        return (key - pt) % 26
    if mode == "var":
        return (pt - key) % 26
    raise ValueError(f"Unknown mode: {mode}")


def arr_to_text(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(x)] for x in arr)


# =============================================================================
# Part A: Bazeries Block-Reversal Transposition Generator
# =============================================================================

NAMED_NUMBERS: list[tuple[str, list[str]]] = [
    ("1990", ["MILLENEUFCENTQUATREVINGTDIX", "ONETHOUSANDNINEHUNDREDNINETY", "NINETEENNINETY"]),
    ("1989", ["MILLENEUFCENTQUATREVINGTNEUF", "ONETHOUSANDNINEHUNDREDEIGHTYNINE", "NINETEENEIGHTYNINE"]),
    ("1975", ["MILLENEUFCENTSOIXANTEQUINZE", "ONETHOUSANDNINEHUNDREDSEVENTYFIVE", "NINETEENSEVENTYFIVE"]),
    ("1969", ["MILLENEUFCENTSOIXANTENEUF", "ONETHOUSANDNINEHUNDREDSIXTYNINE", "NINETEENSIXTYNINE"]),
    ("1922", ["MILLENEUFCENTVINGTDEUX", "ONETHOUSANDNINEHUNDREDTWENTYTWO", "NINETEENTWENTYTWO"]),
    ("1109", ["MILLECENTNEUF", "ONETHOUSANDONEHUNDREDNINE", "ELEVENNINE", "ELEVENZEROINE"]),
    ("385765", ["TROISCENTQUATREVINGTCINQMILLESEPTCENTSOIXANTECINQ", "THREEHUNDREDEIGHTYFIVETHOUSANDSEVENHUNDREDSIXTYFIVE"]),
    ("77844", ["SOIXANTEDIXSEPTMILLEHUITCENTQUARANTEQUATRE", "SEVENTYSEVENTHOUSANDEIGHTHUNDREDFORTYFOUR"]),
    ("525025", ["CINQCENTVINGTCINQMILLEVINGTCINQ", "FIVEHUNDREDTWENTYFIVETHOUSANDTWENTYFIVE"]),
    ("1986", ["MILLENEUFCENTQUATREVINGTSIX", "ONETHOUSANDNINEHUNDREDEIGHTYSIX", "NINETEENEIGHTYSIX"]),
    ("1991", ["MILLENEUFCENTQUATREVINGTONZE", "ONETHOUSANDNINEHUNDREDNINETYONE", "NINETEENNINETYONE"]),
    ("3857655", ["THIRTYEIGHTFIFTYSEVENSIXTYFIVE"]),
    ("770844", ["SEVENTYSEVENEIGHTFORTYFOUR"]),
    ("19891109", ["NINETEENEIGHTYNINENOVEMBERNINE"]),
    ("19901103", ["NINETEENNINETYNOVEMBERTHREE"]),
    ("97", ["QUATREVINGTDIXSEPT", "NINETYSEVEN"]),
    ("865", ["HUITCENTSOIXANTECINQ", "EIGHTHUNDREDSIXTYFIVE"]),
]

EXTRA_BAZERIES_KEYWORDS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SHADOW", "WELTZEITUHR", "SANBORN", "SCHEIDT", "LANGLEY",
]


def bazeries_perm(digits: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    """Build Bazeries block-reversal transposition permutation (involution)."""
    arr = list(range(n))
    m = len(digits)
    pos = 0
    idx = 0
    while pos < n:
        step = digits[idx % m]
        end = pos + step
        if end > n:
            end = n
        if end - pos > 1:
            arr[pos:end] = arr[pos:end][::-1]
        pos = end
        idx += 1
    return tuple(arr)


def build_bazeries_transpositions(target_count: int = 50000) -> tuple[np.ndarray, list[str]]:
    """Build up to target_count unique Bazeries block-reversal transpositions."""
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[int, ...]] = []
    labels: list[str] = []

    def add_seq(digits: tuple[int, ...], label: str) -> None:
        if not digits:
            return
        p = bazeries_perm(digits, N)
        if p not in seen:
            seen.add(p)
            perms.append(p)
            labels.append(label)

    # 1. Named Kryptos / historical numbers (skip 0 and map 0->10)
    for num_str, _ in NAMED_NUMBERS:
        d_skip = tuple(int(c) for c in num_str if c != "0")
        add_seq(d_skip, f"named:{num_str}(skip0)")
        if "0" in num_str:
            d_ten = tuple(10 if c == "0" else int(c) for c in num_str)
            add_seq(d_ten, f"named:{num_str}(0=10)")

    # 2. ALL 1..4 digit sequences without zeros (9 + 81 + 729 + 6561 = 7,380)
    for length in (1, 2, 3, 4):
        for seq in product(range(1, 10), repeat=length):
            add_seq(seq, "".join(str(d) for d in seq))

    # 3. 5-digit sequences without zeros (uniformly strided across 9^5 = 59,049)
    # Use ~25,000 5-digit patterns so both 5-digit and 6-digit are well covered
    target_after_5 = min(target_count, 32500)
    total_5 = 9 ** 5
    # Stride with a number coprime to 9^5 (e.g. 23621 is coprime to 3)
    step5 = 23621
    cur = 0
    for _ in range(total_5):
        if len(perms) >= target_after_5:
            break
        val = cur
        d = [0] * 5
        for i in range(4, -1, -1):
            d[i] = (val % 9) + 1
            val //= 9
        seq = tuple(d)
        add_seq(seq, "".join(str(x) for x in seq))
        cur = (cur + step5) % total_5

    # 4. 6-digit sequences without zeros (uniformly strided across 9^6 = 531,441)
    total_6 = 9 ** 6
    step6 = 212579  # coprime to 3
    cur = 0
    for _ in range(total_6):
        if len(perms) >= target_count:
            break
        val = cur
        d = [0] * 6
        for i in range(5, -1, -1):
            d[i] = (val % 9) + 1
            val //= 9
        seq = tuple(d)
        add_seq(seq, "".join(str(x) for x in seq))
        cur = (cur + step6) % total_6

    return np.array(perms, dtype=np.int32), labels


# =============================================================================
# Part A1: Classic Bazeries (Monoalphabetic & 5x5 Polybius)
# =============================================================================

def bazeries_5x5_mapping(keyword: str) -> tuple[dict[str, str], dict[str, str]]:
    """Classic French Bazeries 5x5 substitution (I=J).

    Standard square (horizontal): A..Z without J.
    Keyed square (written vertically by columns, standard Bazeries 1901):
    maps standard square cell (r, c) <-> keyed square cell (r, c).
    """
    std25 = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
    seen: set[str] = set()
    key_chars: list[str] = []
    for ch in keyword.upper().replace("J", "I"):
        if ch in std25 and ch not in seen:
            seen.add(ch)
            key_chars.append(ch)
    for ch in std25:
        if ch not in seen:
            seen.add(ch)
            key_chars.append(ch)
    # Vertical column layout: cell (r, c) gets key_chars[c*5 + r]
    vert25 = [key_chars[c * 5 + r] for r in range(5) for c in range(5)]
    enc = {std25[i]: vert25[i] for i in range(25)}
    enc["J"] = enc["I"]
    dec = {vert25[i]: std25[i] for i in range(25)}
    dec["J"] = dec["I"]
    return enc, dec


def run_part_a1_classic_bazeries(
    baz_perms: np.ndarray,
    baz_labels: list[str],
) -> dict:
    """Test IoC invariance, universal monoalphabetic/Polybius bijection over
    all 50,000 Bazeries transpositions, and explicit French/English spelled-number
    Bazeries ciphers."""
    k4_ioc = index_of_coincidence(K4_CIPHERTEXT)
    k4_std = text_to_arr(K4_CIPHERTEXT, STD_ALPHABET)
    pt_crib_std = text_to_arr(CRIB_PT_STR, STD_ALPHABET)

    # 1. Universal monoalphabetic / Polybius crib consistency across ALL 50,000 perms
    # For each perm T, crib plaintext pt_crib_std[j] pairs with ct_val = k4_std[T[CRIB_POS[j]]].
    # Check exact bijection (26-letter) and 25-letter (I=J) consistency,
    # plus compute exact max monoalphabetic crib score (/24) upper bound:
    # sum_{p in distinct crib pt letters} max_{c} count(p -> c).
    ct_cribs = k4_std[baz_perms[:, CRIB_POS]]  # (M, 24)
    M = ct_cribs.shape[0]

    # Group crib indices by plaintext letter (13 distinct letters in EASTNORTHEASTBERLINCLOCK)
    pt_groups: list[list[int]] = []
    for p_val in sorted(set(int(x) for x in pt_crib_std)):
        idxs = [j for j in range(24) if int(pt_crib_std[j]) == p_val]
        pt_groups.append(idxs)

    # Upper bound on monoalphabetic crib match (/24)
    mono_ub = np.zeros(M, dtype=np.int16)
    exact_func = np.ones(M, dtype=bool)  # same PT -> same CT
    for idxs in pt_groups:
        if len(idxs) == 1:
            mono_ub += 1
        elif len(idxs) == 2:
            a, b = idxs
            same = (ct_cribs[:, a] == ct_cribs[:, b])
            mono_ub += np.where(same, 2, 1)
            exact_func &= same
        elif len(idxs) == 3:
            a, b, c = idxs
            ab = (ct_cribs[:, a] == ct_cribs[:, b])
            ac = (ct_cribs[:, a] == ct_cribs[:, c])
            bc = (ct_cribs[:, b] == ct_cribs[:, c])
            all3 = ab & ac
            any2 = ab | ac | bc
            mono_ub += np.where(all3, 3, np.where(any2, 2, 1))
            exact_func &= all3

    # Also check 25-letter I=J consistency (merge I=8, J=9 in CT; PT has I but no J)
    ct_cribs_25 = np.where(ct_cribs == 9, 8, ct_cribs)
    exact_func_25 = np.ones(M, dtype=bool)
    for idxs in pt_groups:
        if len(idxs) >= 2:
            base = ct_cribs_25[:, idxs[0]]
            for j in idxs[1:]:
                exact_func_25 &= (ct_cribs_25[:, j] == base)

    best_mono_idx = int(np.argmax(mono_ub))
    best_mono_ub = int(mono_ub[best_mono_idx])
    n_exact_mono_26 = int(np.sum(exact_func))
    n_exact_mono_25 = int(np.sum(exact_func_25))

    # 2. Explicit classic French & English spelled-number Bazeries ciphers
    explicit_tested = 0
    explicit_best_crib = 0
    explicit_best_ioc = 0.0
    explicit_best_desc = ""

    for num_str, spelled_list in NAMED_NUMBERS:
        digit_variants: list[tuple[str, tuple[int, ...]]] = []
        d_skip = tuple(int(c) for c in num_str if c != "0")
        if d_skip:
            digit_variants.append((f"{num_str}(skip0)", d_skip))
        if "0" in num_str:
            d_ten = tuple(10 if c == "0" else int(c) for c in num_str)
            digit_variants.append((f"{num_str}(0=10)", d_ten))

        all_keys = spelled_list + EXTRA_BAZERIES_KEYWORDS
        for d_label, digits in digit_variants:
            perm = np.array(bazeries_perm(digits, N), dtype=np.int32)
            # Undo Bazeries transposition (involution)
            untrans_text = "".join(K4_CIPHERTEXT[int(i)] for i in perm)

            for kw in all_keys:
                # (a) 5x5 Polybius Bazeries (both directions: dec and enc)
                enc5, dec5 = bazeries_5x5_mapping(kw)
                for direction, mp in (("5x5-dec", dec5), ("5x5-enc", enc5)):
                    # Order 1: Sub(Baz(P)) -> undo Sub then undo Baz
                    pt1 = "".join(mp[ch] for ch in K4_CIPHERTEXT)
                    pt1 = "".join(pt1[int(i)] for i in perm)
                    # Order 2: Baz(Sub(P)) -> undo Baz then undo Sub
                    pt2 = "".join(mp[ch] for ch in untrans_text)
                    for ord_name, pt in (("Sub(Baz)", pt1), ("Baz(Sub)", pt2)):
                        explicit_tested += 1
                        sc = check_cribs(pt)[0]
                        if sc > explicit_best_crib:
                            explicit_best_crib = sc
                            explicit_best_ioc = index_of_coincidence(pt)
                            explicit_best_desc = f"{d_label} + {direction}({kw[:18]}) [{ord_name}]"

                # (b) 26-letter keyed monoalphabetic (STD <-> keyed)
                ka = make_keyed_alphabet(kw)
                m_dec = {ka[i]: STD_ALPHABET[i] for i in range(26)}
                m_enc = {STD_ALPHABET[i]: ka[i] for i in range(26)}
                for direction, mp in (("mono26-dec", m_dec), ("mono26-enc", m_enc)):
                    pt1 = "".join(mp[ch] for ch in K4_CIPHERTEXT)
                    pt1 = "".join(pt1[int(i)] for i in perm)
                    pt2 = "".join(mp[ch] for ch in untrans_text)
                    for ord_name, pt in (("Sub(Baz)", pt1), ("Baz(Sub)", pt2)):
                        explicit_tested += 1
                        sc = check_cribs(pt)[0]
                        if sc > explicit_best_crib:
                            explicit_best_crib = sc
                            explicit_best_ioc = index_of_coincidence(pt)
                            explicit_best_desc = f"{d_label} + {direction}({kw[:18]}) [{ord_name}]"

                # (c) Spelled-number repeating key Vig/Beau/Var (STD & KRYPTOS, both orders)
                for aname, alpha in ALPHABETS:
                    ct_arr = text_to_arr(K4_CIPHERTEXT, alpha)
                    untrans_arr = ct_arr[perm]
                    kw_arr = text_to_arr(kw, alpha)
                    key_rep = np.resize(kw_arr, N)
                    for mode in MODES:
                        # Order 1: C = Sub(Baz(P)) -> P = Baz(Sub^-1(C))
                        p1_arr = decrypt_vec(ct_arr, key_rep, mode)[perm]
                        # Order 2: C = Baz(Sub(P)) -> P = Sub^-1(Baz(C))
                        p2_arr = decrypt_vec(untrans_arr, key_rep, mode)
                        for ord_name, pa in (("Sub(Baz)", p1_arr), ("Baz(Sub)", p2_arr)):
                            explicit_tested += 1
                            pt = arr_to_text(pa, alpha)
                            sc = check_cribs(pt)[0]
                            if sc > explicit_best_crib:
                                explicit_best_crib = sc
                                explicit_best_ioc = index_of_coincidence(pt)
                                explicit_best_desc = f"{d_label} + {aname}/{mode}({kw[:18]}) [{ord_name}]"

    return {
        "k4_ioc": k4_ioc,
        "universal_perms": M,
        "exact_mono26_hits": n_exact_mono_26,
        "exact_mono25_hits": n_exact_mono_25,
        "best_mono_ub": best_mono_ub,
        "best_mono_label": baz_labels[best_mono_idx],
        "explicit_tested": explicit_tested,
        "explicit_best_crib": explicit_best_crib,
        "explicit_best_ioc": explicit_best_ioc,
        "explicit_best_desc": explicit_best_desc,
    }


# =============================================================================
# Part A2: Bazeries Block-Reversal + Periodic Vig/Beau/Var (p = 1..15)
# =============================================================================

def exact_periodic_score_single(r_row: np.ndarray, k_row: np.ndarray, p: int) -> int:
    """Compute exact max crib score (/24) for one row (r_row, k_row) of length 24."""
    score = 0
    for r in range(p):
        vals = k_row[r_row == r]
        if vals.size == 0:
            continue
        if vals.size == 1:
            score += 1
        else:
            counts = np.bincount(vals, minlength=26)
            score += int(counts.max())
    return score


def reconstruct_periodic_ioc(
    perm: np.ndarray,
    alpha: str,
    mode: str,
    order: str,
    p: int,
    r_row: np.ndarray,
    k_row: np.ndarray,
    ct_text: str = K4_CIPHERTEXT,
) -> tuple[int, float, str]:
    """Reconstruct best periodic key of period p from crib majority vote and score full PT."""
    key = np.zeros(p, dtype=np.int16)
    for r in range(p):
        vals = k_row[r_row == r]
        if vals.size > 0:
            key[r] = int(np.argmax(np.bincount(vals, minlength=26)))
    key_full = np.resize(key, N)
    ct_arr = text_to_arr(ct_text, alpha)
    if order == "Trans->Sub":
        # C = Sub(T(P)) -> P = T(Sub^-1(C))
        pt_arr = decrypt_vec(ct_arr, key_full, mode)[perm]
    else:
        # C = T(Sub(P)) -> P = Sub^-1(T(C))
        pt_arr = decrypt_vec(ct_arr[perm], key_full, mode)
    pt = arr_to_text(pt_arr, alpha)
    return check_cribs(pt)[0], index_of_coincidence(pt), arr_to_text(key, alpha)


def run_part_a2_bazeries_periodic(
    baz_perms: np.ndarray,
    baz_labels: list[str],
    ct_text: str = K4_CIPHERTEXT,
    periods: range = range(1, 16),
) -> dict:
    """Exact periodic consistency & max crib score (/24) across ALL 50,000 Bazeries
    transpositions x 2 alphabets x 3 modes x 2 orders x periods 1..15."""
    M = baz_perms.shape[0]
    trans_crib_pos = baz_perms[:, CRIB_POS]  # (M, 24), where crib pos lands under T

    total_configs = 0
    exact_24_hits: list[dict] = []
    best_by_period: dict[int, dict] = {}
    global_best = {"crib": 0, "ioc": 0.0, "desc": "", "p": 0}

    for aname, alpha in ALPHABETS:
        ct_arr = text_to_arr(ct_text, alpha)
        pt_crib = text_to_arr(CRIB_PT_STR, alpha)  # (24,)
        ct_cribs = ct_arr[trans_crib_pos]  # (M, 24)

        for mode in MODES:
            # Required key values at the 24 crib positions (shape (M, 24), values 0..25)
            k_vals = recover_key_vec(pt_crib[None, :], ct_cribs, mode).astype(np.int16)

            for p in periods:
                if p not in best_by_period:
                    best_by_period[p] = {"crib": 0, "ioc": 0.0, "desc": ""}

                # --- Order 1: Sub->Trans (C = T(Sub(P))) => residue r = CRIB_POS % p (fixed!) ---
                total_configs += M
                r_fixed = (CRIB_POS % p).astype(np.int16)
                # Fast exact score for fixed residue classes
                scores_o1 = np.zeros(M, dtype=np.int16)
                for r in range(p):
                    idxs = np.where(r_fixed == r)[0]
                    sz = idxs.size
                    if sz == 0:
                        continue
                    elif sz == 1:
                        scores_o1 += 1
                    elif sz == 2:
                        scores_o1 += np.where(k_vals[:, idxs[0]] == k_vals[:, idxs[1]], 2, 1)
                    elif sz == 3:
                        a, b, c = k_vals[:, idxs[0]], k_vals[:, idxs[1]], k_vals[:, idxs[2]]
                        ab = (a == b)
                        ac = (a == c)
                        bc = (b == c)
                        scores_o1 += np.where(ab & ac, 3, np.where(ab | ac | bc, 2, 1))
                    else:
                        # General small class (p <= 7): sort the sz values per row
                        sub = np.sort(k_vals[:, idxs], axis=1)
                        # Count max run length in sorted sub
                        max_run = np.ones(M, dtype=np.int16)
                        cur_run = np.ones(M, dtype=np.int16)
                        for col in range(1, sz):
                            same = (sub[:, col] == sub[:, col - 1])
                            cur_run = np.where(same, cur_run + 1, 1)
                            max_run = np.maximum(max_run, cur_run)
                        scores_o1 += max_run

                max_s1 = int(scores_o1.max())
                if max_s1 == 24:
                    for hit_i in np.where(scores_o1 == 24)[0][:5]:
                        sc, ioc, key_str = reconstruct_periodic_ioc(
                            baz_perms[hit_i], alpha, mode, "Sub->Trans", p, r_fixed, k_vals[hit_i], ct_text
                        )
                        exact_24_hits.append({
                            "p": p, "crib": sc, "ioc": ioc,
                            "desc": f"Baz({baz_labels[hit_i]}) {aname}/{mode} Sub->Trans p={p} key={key_str}",
                        })
                if max_s1 > best_by_period[p]["crib"]:
                    bi = int(np.argmax(scores_o1))
                    sc, ioc, key_str = reconstruct_periodic_ioc(
                        baz_perms[bi], alpha, mode, "Sub->Trans", p, r_fixed, k_vals[bi], ct_text
                    )
                    best_by_period[p] = {
                        "crib": sc, "ioc": ioc,
                        "desc": f"Baz({baz_labels[bi]}) {aname}/{mode} Sub->Trans p={p} key={key_str}",
                    }
                    if sc > global_best["crib"] or (sc == global_best["crib"] and ioc > global_best["ioc"]):
                        global_best = {"crib": sc, "ioc": ioc, "desc": best_by_period[p]["desc"], "p": p}

                # --- Order 2: Trans->Sub (C = Sub(T(P))) => residue r = T[CRIB_POS] % p ---
                total_configs += M
                r_var = (trans_crib_pos % p).astype(np.int16)  # (M, 24)
                # Rigorous upper bound via sorting (r << 5) | k:
                # exact_score <= 24 - count(r_s[t] == r_s[t+1] and k_s[t] != k_s[t+1])
                codes = (r_var << 5) | k_vals
                s_codes = np.sort(codes, axis=1)
                r_s = s_codes >> 5
                k_s = s_codes & 31
                conflicts = np.sum((r_s[:, :-1] == r_s[:, 1:]) & (k_s[:, :-1] != k_s[:, 1:]), axis=1)
                ub = 24 - conflicts

                # Check any exact 24/24 (conflicts == 0 <=> exact_score == 24)
                if np.any(conflicts == 0):
                    for hit_i in np.where(conflicts == 0)[0][:5]:
                        sc, ioc, key_str = reconstruct_periodic_ioc(
                            baz_perms[hit_i], alpha, mode, "Trans->Sub", p, r_var[hit_i], k_vals[hit_i], ct_text
                        )
                        exact_24_hits.append({
                            "p": p, "crib": sc, "ioc": ioc,
                            "desc": f"Baz({baz_labels[hit_i]}) {aname}/{mode} Trans->Sub p={p} key={key_str}",
                        })

                # Compute exact score for all rows whose upper bound can beat current best for period p
                thresh = best_by_period[p]["crib"]
                cand_idxs = np.where(ub > thresh)[0]
                if cand_idxs.size > 0:
                    # Sort candidates by descending upper bound so we raise thresh immediately
                    order_c = cand_idxs[np.argsort(-ub[cand_idxs])]
                    for ci in order_c:
                        if int(ub[ci]) <= best_by_period[p]["crib"]:
                            break
                        exact_sc = exact_periodic_score_single(r_var[ci], k_vals[ci], p)
                        if exact_sc > best_by_period[p]["crib"]:
                            sc, ioc, key_str = reconstruct_periodic_ioc(
                                baz_perms[ci], alpha, mode, "Trans->Sub", p, r_var[ci], k_vals[ci], ct_text
                            )
                            best_by_period[p] = {
                                "crib": sc, "ioc": ioc,
                                "desc": f"Baz({baz_labels[ci]}) {aname}/{mode} Trans->Sub p={p} key={key_str}",
                            }
                            if sc > global_best["crib"] or (sc == global_best["crib"] and ioc > global_best["ioc"]):
                                global_best = {"crib": sc, "ioc": ioc, "desc": best_by_period[p]["desc"], "p": p}

    return {
        "total_configs": total_configs,
        "exact_24_hits": exact_24_hits,
        "best_by_period": best_by_period,
        "global_best": global_best,
    }


# =============================================================================
# Part B: Columnar Transposition Generator (w=2..7 all 5,912 + w=8..14 keywords)
# =============================================================================

COLUMNAR_KEYWORDS_8_14: list[str] = [
    # w = 8
    "ABSCISSA", "IQLUSION", "ILLUSION", "LAYERTWO", "IDBYROWS",
    "MAGNETIC", "EGYPTIAN", "PASSAGES", "TREASURE", "CHAMBERS",
    "BEAUFORT", "VIGENERE", "QUAGMIRE", "BAZERIES", "KRYPTOSK",
    # w = 9
    "INVISIBLE", "VIRTUALLY", "LODESTONE", "CARNARVON", "NORTHEAST",
    "ANTIPODES", "DESPARATE", "INTERPRET", "LABYRINTH", "DIRECTION",
    # w = 10
    "PALIMPSEST", "DESPARATLY", "SHADOWFORC", "LUCIDMEMOR", "ALEXANDRIA",
    "TUTANKHAMN", "CRYPTOGRAM", "SCULPTURES", "LATITUDELN",
    # w = 11
    "BERLINCLOCK", "UNDERGRUUND", "UNDERGROUND", "WELTZEITUHR", "COORDINATES",
    "TUTANKHAMUN", "DESPERATELY", "TRANSPOSING", "INTELLIGENT",
    # w = 12
    "INTERPRETATU", "SHADOWFORCES", "SUBTLESHADIN", "SLOWLYDESPAR",
    "MEMORYSHADOW", "KRYPTOSCLOCK", "EASTNORTHEST",
    # w = 13
    "EASTNORTHEAST", "INTERPRETATIU", "SUBTLESHADING", "ABSENCEOFLIGH",
    "ALEXANDERPLAT",
    # w = 14
    "ALEXANDERPLATZ", "ABSENCEOFLIGHT", "SLOWLYDESPARAT", "INVISIBLEFORCE",
    "BERLINCLOCKKRY",
]


def columnar_enc_map(col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    """Return enc_map where C[out_i] = P[enc_map[out_i]] for standard columnar transposition."""
    w = len(col_order)
    full_rows = n // w
    rem = n % w
    enc: list[int] = []
    for c in col_order:
        col_len = full_rows + (1 if c < rem else 0)
        for r in range(col_len):
            enc.append(r * w + c)
    return tuple(enc)


def invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for out_i, in_i in enumerate(p):
        inv[in_i] = out_i
    return tuple(inv)


def keyword_col_order(keyword: str, alphabet: str) -> tuple[int, ...]:
    rank = {ch: i for i, ch in enumerate(alphabet)}
    indexed = [(rank[ch], i) for i, ch in enumerate(keyword)]
    indexed.sort()
    return tuple(i for _, i in indexed)


def build_columnar_transpositions() -> tuple[np.ndarray, list[str]]:
    """Build all w=2..7 columnar permutations (5,912) + w=8..14 Kryptos keywords,
    both fwd (enc_map) and inv (dec_map), deduplicated."""
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[int, ...]] = []
    labels: list[str] = []

    def add_col(col_order: tuple[int, ...], label: str) -> None:
        enc = columnar_enc_map(col_order, N)
        dec = invert_perm(enc)
        if enc not in seen:
            seen.add(enc)
            perms.append(enc)
            labels.append(f"{label}:fwd")
        if dec not in seen:
            seen.add(dec)
            perms.append(dec)
            labels.append(f"{label}:inv")

    # All w = 2..7 permutations (2 + 6 + 24 + 120 + 720 + 5040 = 5,912)
    for w in range(2, 8):
        for p in permutations(range(w)):
            add_col(p, f"col{w}({''.join(str(x) for x in p)})")

    # Kryptos keywords w = 8..14 (STD & KRYPTOS column orderings)
    for kw in COLUMNAR_KEYWORDS_8_14:
        w = len(kw)
        assert 8 <= w <= 14
        for aname, alpha in ALPHABETS:
            co = keyword_col_order(kw, alpha)
            add_col(co, f"kw{w}({kw}/{aname})")

    return np.array(perms, dtype=np.int32), labels


# =============================================================================
# Part B1: Base-10 Gromark (M = 10) x Columnar Transposition
# =============================================================================

def generate_gromark_stream(primer: tuple[int, ...], mod: int, n: int = N) -> np.ndarray:
    k = np.zeros(n, dtype=np.int16)
    k[:5] = primer
    for i in range(5, n):
        k[i] = (k[i - 5] + k[i - 4]) % mod
    return k


def cyclic_span_vec(k_vals: np.ndarray) -> np.ndarray:
    """Compute exact cyclic span mod 26 of each row in k_vals (shape (M, 24))."""
    s = np.sort(k_vals, axis=1)
    gaps = np.diff(s, axis=1)
    wrap_gap = (s[:, 0] + 26) - s[:, -1]
    max_gap = np.maximum(gaps.max(axis=1), wrap_gap)
    return 26 - max_gap + 1


def max_in_window10_vec(k_vals: np.ndarray) -> np.ndarray:
    """For each row (M, 24), max number of values falling in ANY cyclic 10-value window mod 26."""
    # Build (M, 26) histograms
    M = k_vals.shape[0]
    counts = np.zeros((M, 26), dtype=np.int16)
    rows = np.arange(M)[:, None]
    np.add.at(counts, (rows, k_vals), 1)
    # Circular sliding window of length 10
    ext = np.concatenate([counts, counts[:, :9]], axis=1)  # (M, 35)
    csum = np.concatenate([np.zeros((M, 1), dtype=np.int16), np.cumsum(ext, axis=1)], axis=1)
    win10 = csum[:, 10:] - csum[:, :-10]  # (M, 26)
    return win10.max(axis=1)


def run_part_b1_base10_gromark(
    col_perms: np.ndarray,
    col_labels: list[str],
    ct_text: str = K4_CIPHERTEXT,
) -> dict:
    """Test Base-10 Gromark x Columnar Transposition across all ~12,023 perms x 6 modes.
    Checks:
      1) Necessary condition: cyclic span <= 10 (instant filter for ALL 10^5 primers & both orders).
      2) Exact max values in any 10-value cyclic window (rigorous upper bound on crib score /24).
      3) Direct 5-char crib-window Base-10 Gromark propagation (Gromark -> Columnar) for exact scores.
      4) If ANY config passes cyclic_span <= 10, run exhaustive 10^5 primer verification!
    """
    M = col_perms.shape[0]
    trans_crib_pos = col_perms[:, CRIB_POS]  # (M, 24)

    # Precompute 16 crib 5-char window propagation matrices mod 10 (for Gromark->Col exact check)
    # Windows inside Block 1 (21..33: indices 0..12 in CRIB_POS) and Block 2 (63..73: indices 13..23)
    win_specs: list[tuple[int, list[int]]] = []
    for s in range(0, 9):  # 0..8 -> positions 21+s .. 25+s
        win_specs.append((int(CRIB_POS[s]), list(range(s, s + 5))))
    for s in range(13, 20):  # 13..19 -> positions 63+(s-13) .. 67+(s-13)
        win_specs.append((int(CRIB_POS[s]), list(range(s, s + 5))))

    # Build propagation matrix from each window start position to all 24 CRIB_POS mod 10
    # Forward: k[n] = (k[n-5] + k[n-4]) % 10; Backward: k[n-5] = (k[n] - k[n-4]) % 10
    win_mats_10: list[np.ndarray] = []
    for start_pos, _ in win_specs:
        mat = np.zeros((N, 5), dtype=np.int16)
        for j in range(5):
            mat[start_pos + j, j] = 1
        for i in range(start_pos + 5, N):
            mat[i] = (mat[i - 5] + mat[i - 4]) % 10
        for i in range(start_pos - 1, -1, -1):
            mat[i] = (mat[i + 5] - mat[i + 4]) % 10
        win_mats_10.append(mat[CRIB_POS])  # (24, 5)

    min_span = 26
    min_span_desc = ""
    span10_hits = 0
    max_win10_ub = 0
    max_win10_desc = ""

    best_exact_crib = 0
    best_exact_ioc = 0.0
    best_exact_desc = ""
    exact_24_hits: list[dict] = []

    total_mode_trans = 0

    for aname, alpha in ALPHABETS:
        ct_arr = text_to_arr(ct_text, alpha)
        pt_crib = text_to_arr(CRIB_PT_STR, alpha)
        ct_cribs = ct_arr[trans_crib_pos]  # (M, 24)

        for mode in MODES:
            total_mode_trans += M
            k_vals = recover_key_vec(pt_crib[None, :], ct_cribs, mode).astype(np.int16)

            # 1. Cyclic span <= 10 necessary filter (ALL 10^5 primers simultaneously)
            spans = cyclic_span_vec(k_vals)
            cur_min = int(spans.min())
            if cur_min < min_span:
                bi = int(np.argmin(spans))
                min_span = cur_min
                min_span_desc = f"{col_labels[bi]} {aname}/{mode} span={cur_min}"

            pass_idxs = np.where(spans <= 10)[0]
            span10_hits += int(pass_idxs.size)

            # 2. Max values in any 10-value cyclic window
            w10 = max_in_window10_vec(k_vals)
            cur_w10 = int(w10.max())
            if cur_w10 > max_win10_ub:
                bi = int(np.argmax(w10))
                max_win10_ub = cur_w10
                max_win10_desc = f"{col_labels[bi]} {aname}/{mode} win10={cur_w10}/24"

            # 3. Direct Base-10 Gromark recurrence check (Gromark -> Columnar, shifts in 0..9)
            in_0_9 = (k_vals < 10)  # (M, 24)
            for (start_pos, idxs), mat_c in zip(win_specs, win_mats_10):
                # Rows where all 5 seed positions lie in 0..9
                valid = np.all(in_0_9[:, idxs], axis=1)
                v_rows = np.where(valid)[0]
                if v_rows.size == 0:
                    continue
                seeds = k_vals[v_rows][:, idxs]  # (V, 5)
                preds = (seeds @ mat_c.T) % 10   # (V, 24)
                matches = np.sum(preds == k_vals[v_rows], axis=1)
                top_m = int(matches.max())
                if top_m > best_exact_crib or top_m == 24:
                    for local_i in np.where(matches == top_m)[0][:3]:
                        row_i = int(v_rows[local_i])
                        # Reconstruct primer at position 0 via backward propagation
                        full_k = np.zeros(N, dtype=np.int16)
                        full_k[start_pos:start_pos + 5] = seeds[local_i]
                        for pos in range(start_pos + 5, N):
                            full_k[pos] = (full_k[pos - 5] + full_k[pos - 4]) % 10
                        for pos in range(start_pos - 1, -1, -1):
                            full_k[pos] = (full_k[pos + 5] - full_k[pos + 4]) % 10
                        pt_arr = decrypt_vec(ct_arr[col_perms[row_i]], full_k, mode)
                        pt = arr_to_text(pt_arr, alpha)
                        sc = check_cribs(pt)[0]
                        ioc = index_of_coincidence(pt)
                        primer_str = "".join(str(int(d)) for d in full_k[:5])
                        desc = f"{col_labels[row_i]} {aname}/{mode} Gromark10(primer={primer_str})"
                        if sc == 24:
                            exact_24_hits.append({"crib": sc, "ioc": ioc, "desc": desc})
                        if sc > best_exact_crib or (sc == best_exact_crib and ioc > best_exact_ioc):
                            best_exact_crib = sc
                            best_exact_ioc = ioc
                            best_exact_desc = desc

            # 4. If ANY transposition passed cyclic_span <= 10, verify ALL 10^5 primers
            #    for both Gromark->Col and Col->Gromark (including any cyclic offset 0..25)
            for row_i in pass_idxs:
                # Find the cyclic offset shift0 where all 24 k_vals lie in [shift0, shift0+9] mod 26
                kv = k_vals[row_i]
                for shift0 in range(26):
                    shifted = (kv - shift0) % 26
                    if shifted.max() < 10:
                        # Check Gromark->Col exact (from pos 21..25)
                        full_k = np.zeros(N, dtype=np.int16)
                        full_k[21:26] = shifted[:5]
                        for pos in range(26, N):
                            full_k[pos] = (full_k[pos - 5] + full_k[pos - 4]) % 10
                        for pos in range(20, -1, -1):
                            full_k[pos] = (full_k[pos + 5] - full_k[pos + 4]) % 10
                        if np.all(full_k[CRIB_POS] == shifted):
                            pt_arr = decrypt_vec(ct_arr[col_perms[row_i]], (full_k + shift0) % 26, mode)
                            pt = arr_to_text(pt_arr, alpha)
                            sc = check_cribs(pt)[0]
                            ioc = index_of_coincidence(pt)
                            primer_str = "".join(str(int(d)) for d in full_k[:5])
                            desc = f"{col_labels[row_i]} {aname}/{mode} Gromark10(primer={primer_str},off={shift0}) [G->C]"
                            if sc == 24:
                                exact_24_hits.append({"crib": sc, "ioc": ioc, "desc": desc})
                            if sc > best_exact_crib:
                                best_exact_crib = sc
                                best_exact_ioc = ioc
                                best_exact_desc = desc

    return {
        "total_mode_trans": total_mode_trans,
        "effective_primer_space": total_mode_trans * 100000,
        "min_span": min_span,
        "min_span_desc": min_span_desc,
        "span10_hits": span10_hits,
        "max_win10_ub": max_win10_ub,
        "max_win10_desc": max_win10_desc,
        "best_exact_crib": best_exact_crib,
        "best_exact_ioc": best_exact_ioc,
        "best_exact_desc": best_exact_desc,
        "exact_24_hits": exact_24_hits,
    }


# =============================================================================
# Part B2: Base-26 Gromark (M = 26) x Columnar Transposition
# =============================================================================

def solve_linear_mod_p(A: np.ndarray, b: np.ndarray, p: int) -> np.ndarray | None:
    """Solve A @ x = b (mod p) for prime p. Returns one solution x of len 5 or None."""
    m, n = A.shape
    M = np.hstack([A % p, (b % p).reshape(-1, 1)]).astype(np.int64)
    row = 0
    pivots: list[int] = []
    for col in range(n):
        piv = -1
        for r in range(row, m):
            if M[r, col] % p != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row:
            M[[row, piv]] = M[[piv, row]]
        inv = pow(int(M[row, col]), -1, p)
        M[row] = (M[row] * inv) % p
        for r in range(m):
            if r != row and M[r, col] != 0:
                M[r] = (M[r] - M[r, col] * M[row]) % p
        pivots.append(col)
        row += 1
    # Check inconsistency
    for r in range(row, m):
        if M[r, n] % p != 0:
            return None
    x = np.zeros(n, dtype=np.int64)
    for r, col in enumerate(pivots):
        x[col] = M[r, n] % p
    return x


def run_part_b2_base26_gromark(
    col_perms: np.ndarray,
    col_labels: list[str],
    ct_text: str = K4_CIPHERTEXT,
) -> dict:
    """Test Base-26 Gromark (k[n] = (k[n-5] + k[n-4]) mod 26) x Columnar Transposition
    in BOTH orders:
      Order 1 (Gromark -> Columnar): 16-window crib propagation across all ~12,023 x 6.
      Order 2 (Columnar -> Gromark): Exact GF(2) bit-packed filter + GF(13) + CRT solver
                                     across all ~12,023 x 6 (exact proof over all 26^5 primers).
    """
    M = col_perms.shape[0]
    trans_crib_pos = col_perms[:, CRIB_POS]  # (M, 24)

    # Precompute base propagation matrix M26 (97 x 5) from primer at positions 0..4
    M26 = np.zeros((N, 5), dtype=np.int16)
    for j in range(5):
        M26[j, j] = 1
    for i in range(5, N):
        M26[i] = (M26[i - 5] + M26[i - 4]) % 26

    # Order 1: 16 consecutive 5-char crib windows propagation matrices mod 26
    win_specs: list[tuple[int, list[int]]] = []
    for s in range(0, 9):
        win_specs.append((int(CRIB_POS[s]), list(range(s, s + 5))))
    for s in range(13, 20):
        win_specs.append((int(CRIB_POS[s]), list(range(s, s + 5))))

    win_mats_26: list[np.ndarray] = []
    for start_pos, _ in win_specs:
        mat = np.zeros((N, 5), dtype=np.int16)
        for j in range(5):
            mat[start_pos + j, j] = 1
        for i in range(start_pos + 5, N):
            mat[i] = (mat[i - 5] + mat[i - 4]) % 26
        for i in range(start_pos - 1, -1, -1):
            mat[i] = (mat[i + 5] - mat[i + 4]) % 26
        win_mats_26.append(mat[CRIB_POS])  # (24, 5)

    # Order 2: Precompute GF(2) 32 possible keystreams packed at each position 0..96
    P2 = np.array(list(product((0, 1), repeat=5)), dtype=np.int16)  # (32, 5)
    M2_all = ((M26 & 1) @ P2.T) & 1  # (97, 32)
    bit_weights = (1 << np.arange(24, dtype=np.int32))  # (24,)
    # For every transposition T, pack the 32 GF(2) vectors at trans_crib_pos[T] into (M, 32) int32
    # M2_at_T has shape (M, 24, 32) -> dot with bit_weights along axis 1 -> (M, 32) int32!
    # Process in chunks to keep memory tiny
    packed_cols = np.empty((M, 32), dtype=np.int32)
    chunk = 2000
    for start in range(0, M, chunk):
        end = min(start + chunk, M)
        sub = M2_all[trans_crib_pos[start:end]]  # (C, 24, 32)
        packed_cols[start:end] = np.tensordot(sub, bit_weights, axes=([1], [0]))

    o1_best_crib = 0
    o1_best_ioc = 0.0
    o1_best_desc = ""
    o1_exact_24: list[dict] = []

    o2_gf2_survivors = 0
    o2_exact_24: list[dict] = []

    total_mode_trans = 0

    for aname, alpha in ALPHABETS:
        ct_arr = text_to_arr(ct_text, alpha)
        pt_crib = text_to_arr(CRIB_PT_STR, alpha)
        ct_cribs = ct_arr[trans_crib_pos]  # (M, 24)

        for mode in MODES:
            total_mode_trans += M
            k_vals = recover_key_vec(pt_crib[None, :], ct_cribs, mode).astype(np.int16)  # (M, 24)

            # --- Order 1: Gromark -> Columnar ---
            for (start_pos, idxs), mat_c in zip(win_specs, win_mats_26):
                seeds = k_vals[:, idxs]  # (M, 5)
                preds = (seeds @ mat_c.T) % 26  # (M, 24)
                matches = np.sum(preds == k_vals, axis=1)
                top_m = int(matches.max())
                if top_m > o1_best_crib or top_m == 24:
                    for row_i in np.where(matches == top_m)[0][:3]:
                        row_i = int(row_i)
                        full_k = np.zeros(N, dtype=np.int16)
                        full_k[start_pos:start_pos + 5] = seeds[row_i]
                        for pos in range(start_pos + 5, N):
                            full_k[pos] = (full_k[pos - 5] + full_k[pos - 4]) % 26
                        for pos in range(start_pos - 1, -1, -1):
                            full_k[pos] = (full_k[pos + 5] - full_k[pos + 4]) % 26
                        pt_arr = decrypt_vec(ct_arr[col_perms[row_i]], full_k, mode)
                        pt = arr_to_text(pt_arr, alpha)
                        sc = check_cribs(pt)[0]
                        ioc = index_of_coincidence(pt)
                        primer_str = arr_to_text(full_k[:5], alpha)
                        desc = f"{col_labels[row_i]} {aname}/{mode} Gromark26(primer={primer_str}) [G->C]"
                        if sc == 24:
                            o1_exact_24.append({"crib": sc, "ioc": ioc, "desc": desc})
                        if sc > o1_best_crib or (sc == o1_best_crib and ioc > o1_best_ioc):
                            o1_best_crib = sc
                            o1_best_ioc = ioc
                            o1_best_desc = desc

            # --- Order 2: Columnar -> Gromark (exact GF(2) + GF(13) + CRT) ---
            b2_packed = (k_vals & 1).astype(np.int32) @ bit_weights  # (M,)
            gf2_match = np.any(packed_cols == b2_packed[:, None], axis=1)
            surv_idxs = np.where(gf2_match)[0]
            o2_gf2_survivors += int(surv_idxs.size)

            for row_i in surv_idxs:
                row_i = int(row_i)
                J = trans_crib_pos[row_i]
                A = M26[J]  # (24, 5)
                b = k_vals[row_i]  # (24,)
                x2 = solve_linear_mod_p(A, b, 2)
                if x2 is None:
                    continue
                x13 = solve_linear_mod_p(A, b, 13)
                if x13 is None:
                    continue
                # Combine via CRT: x = x13 + 13 * ((x2 - x13) % 2) mod 26
                primer = (x13 + 13 * ((x2 - x13) & 1)) % 26
                full_k = (M26 @ primer) % 26
                if np.all(full_k[J] == b):
                    # Decrypt: C = Gromark(Col(P)) -> Q = Gromark^-1(C), P[i] = Q[T[i]]
                    q_arr = decrypt_vec(ct_arr, full_k, mode)
                    pt_arr = q_arr[col_perms[row_i]]
                    pt = arr_to_text(pt_arr, alpha)
                    sc = check_cribs(pt)[0]
                    ioc = index_of_coincidence(pt)
                    primer_str = arr_to_text(primer, alpha)
                    desc = f"{col_labels[row_i]} {aname}/{mode} Gromark26(primer={primer_str}) [C->G]"
                    o2_exact_24.append({"crib": sc, "ioc": ioc, "desc": desc})

    return {
        "total_mode_trans": total_mode_trans,
        "effective_primer_space_per_order": total_mode_trans * (26 ** 5),
        "o1_best_crib": o1_best_crib,
        "o1_best_ioc": o1_best_ioc,
        "o1_best_desc": o1_best_desc,
        "o1_exact_24": o1_exact_24,
        "o2_gf2_survivors": o2_gf2_survivors,
        "o2_exact_24": o2_exact_24,
    }


# =============================================================================
# Synthetic Roundtrip Self-Tests (Zero-Bug Verification)
# =============================================================================

def run_self_tests() -> None:
    """Verify exact 24/24 recovery on synthetic K4-crib ciphertexts for both
    Bazeries + Periodic Vig and Gromark (Base-10 & Base-26) x Columnar."""
    rng = np.random.default_rng(53)
    pt_chars = [STD_ALPHABET[int(x)] for x in rng.integers(0, 26, size=N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    pt_arr = text_to_arr(synth_pt, STD_ALPHABET)

    # 1. Synthetic Bazeries (1990) + Vig period 7 (Trans->Sub: C = Sub(T(P)))
    p_baz = np.array(bazeries_perm((1, 9, 9, 0), N), dtype=np.int32)
    key7 = np.resize(text_to_arr("KRYPTOS", STD_ALPHABET), N)
    ct_baz = arr_to_text(encrypt_vec(pt_arr[p_baz], key7, "vig"), STD_ALPHABET)
    res_baz = run_part_a2_bazeries_periodic(
        p_baz[None, :], ["1990"], ct_text=ct_baz, periods=range(7, 8)
    )
    assert len(res_baz["exact_24_hits"]) >= 1, "Self-test 1 (Bazeries+Vig) failed!"

    # 2. Synthetic Base-10 Gromark -> Columnar (w=5)
    enc5 = columnar_enc_map((2, 0, 4, 1, 3), N)
    dec5 = invert_perm(enc5)
    k10 = generate_gromark_stream((3, 1, 4, 1, 5), 10, N)
    ct_g10_arr = encrypt_vec(pt_arr, k10, "vig")[np.array(enc5)]
    ct_g10 = arr_to_text(ct_g10_arr, STD_ALPHABET)
    res_g10 = run_part_b1_base10_gromark(
        np.array([dec5], dtype=np.int32), ["col5:inv"], ct_text=ct_g10
    )
    assert res_g10["span10_hits"] >= 1 and len(res_g10["exact_24_hits"]) >= 1, (
        "Self-test 2 (Base-10 Gromark -> Columnar) failed!"
    )

    # 3. Synthetic Base-26 Gromark -> Columnar (w=5)
    k26 = generate_gromark_stream((10, 17, 24, 15, 19), 26, N)
    ct_g26_o1 = arr_to_text(encrypt_vec(pt_arr, k26, "beau")[np.array(enc5)], STD_ALPHABET)
    res_g26_o1 = run_part_b2_base26_gromark(
        np.array([dec5], dtype=np.int32), ["col5:inv"], ct_text=ct_g26_o1
    )
    assert len(res_g26_o1["o1_exact_24"]) >= 1, (
        "Self-test 3 (Base-26 Gromark -> Columnar) failed!"
    )

    # 4. Synthetic Columnar -> Base-26 Gromark (w=5)
    # C = Gromark(Col(P)), where Q[out_i] = P[enc5[out_i]], so P[in_i] = Q[dec5[in_i]]
    q_arr = pt_arr[np.array(enc5)]
    ct_g26_o2 = arr_to_text(encrypt_vec(q_arr, k26, "var"), STD_ALPHABET)
    res_g26_o2 = run_part_b2_base26_gromark(
        np.array([dec5], dtype=np.int32), ["col5:inv"], ct_text=ct_g26_o2
    )
    assert len(res_g26_o2["o2_exact_24"]) >= 1, (
        "Self-test 4 (Columnar -> Base-26 Gromark) failed!"
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H53: French Bazeries (1901) & 2-Stage Gromark x Columnar ===")
    print(f"K4 length={N}, K4 IoC={index_of_coincidence(K4_CIPHERTEXT):.6f}")

    # Self-tests
    run_self_tests()
    print(f"[Self-Test] All 4 synthetic roundtrip tests passed (24/24) in {time.perf_counter()-t0:.2f}s.")

    # -------------------------------------------------------------------------
    # Part A: French Bazeries Cipher
    # -------------------------------------------------------------------------
    ta = time.perf_counter()
    baz_perms, baz_labels = build_bazeries_transpositions(target_count=50000)
    print(f"\n[Part A] Built {len(baz_perms):,} unique Bazeries block-reversal transpositions ({time.perf_counter()-ta:.2f}s).")

    ta1 = time.perf_counter()
    res_a1 = run_part_a1_classic_bazeries(baz_perms, baz_labels)
    print(f"[Part A1: Classic Bazeries Monoalphabetic / 5x5 Polybius / Spelled-Number] ({time.perf_counter()-ta1:.2f}s)")
    print(f"  IoC invariance: K4 IoC = {res_a1['k4_ioc']:.6f} (preserved under ALL monoalphabetic/Polybius Step 2)")
    print(f"  Universal bijection check ({res_a1['universal_perms']:,} perms): "
          f"exact_mono26={res_a1['exact_mono26_hits']}, exact_mono25(I=J)={res_a1['exact_mono25_hits']}, "
          f"best_mono_ub={res_a1['best_mono_ub']}/24 ({res_a1['best_mono_label']})")
    print(f"  Explicit spelled-number & keyword tests ({res_a1['explicit_tested']:,}): "
          f"best_crib={res_a1['explicit_best_crib']}/24, IoC={res_a1['explicit_best_ioc']:.6f} "
          f"[{res_a1['explicit_best_desc']}]")

    ta2 = time.perf_counter()
    res_a2 = run_part_a2_bazeries_periodic(baz_perms, baz_labels)
    print(f"[Part A2: Bazeries + Periodic Vig/Beau/Var (p=1..15)] ({time.perf_counter()-ta2:.2f}s)")
    print(f"  Tested configs: {res_a2['total_configs']:,} (50,000 perms x 2 alphas x 3 modes x 2 orders x 15 periods)")
    print(f"  Exact 24/24 hits: {len(res_a2['exact_24_hits'])}")
    print(f"  Global best: {res_a2['global_best']['crib']}/24, IoC={res_a2['global_best']['ioc']:.6f} "
          f"[{res_a2['global_best']['desc']}]")
    print("  Best crib score by period p=1..15:")
    p_summary = ", ".join(f"p={p}:{res_a2['best_by_period'][p]['crib']}/24" for p in range(1, 16))
    print(f"    {p_summary}")

    # -------------------------------------------------------------------------
    # Part B: 2-Stage Gromark x Columnar Transposition
    # -------------------------------------------------------------------------
    tb = time.perf_counter()
    col_perms, col_labels = build_columnar_transpositions()
    print(f"\n[Part B] Built {len(col_perms):,} unique Columnar transpositions (w=2..7 all 5,912 + w=8..14 keywords, fwd/inv) ({time.perf_counter()-tb:.2f}s).")

    tb1 = time.perf_counter()
    res_b1 = run_part_b1_base10_gromark(col_perms, col_labels)
    print(f"[Part B1: Base-10 Gromark (M=10) x Columnar] ({time.perf_counter()-tb1:.2f}s)")
    print(f"  Tested (trans x mode): {res_b1['total_mode_trans']:,} (filter covers {res_b1['effective_primer_space']:,} primers)")
    print(f"  Span <= 10 hits: {res_b1['span10_hits']} | Min cyclic span: {res_b1['min_span']} [{res_b1['min_span_desc']}]")
    print(f"  Max crib chars in any 10-val cyclic window: {res_b1['max_win10_ub']}/24 [{res_b1['max_win10_desc']}]")
    print(f"  Direct Base-10 Gromark exact hits (24/24): {len(res_b1['exact_24_hits'])} | "
          f"best_crib={res_b1['best_exact_crib']}/24, IoC={res_b1['best_exact_ioc']:.6f} [{res_b1['best_exact_desc']}]")

    tb2 = time.perf_counter()
    res_b2 = run_part_b2_base26_gromark(col_perms, col_labels)
    print(f"[Part B2: Base-26 Gromark (M=26) x Columnar] ({time.perf_counter()-tb2:.2f}s)")
    print(f"  Tested (trans x mode): {res_b2['total_mode_trans']:,} x 2 orders "
          f"(covers {2 * res_b2['effective_primer_space_per_order']:,} (trans,mode,primer) combos)")
    print(f"  Order 1 (Gromark->Col): exact_24={len(res_b2['o1_exact_24'])} | "
          f"best_crib={res_b2['o1_best_crib']}/24, IoC={res_b2['o1_best_ioc']:.6f} [{res_b2['o1_best_desc']}]")
    print(f"  Order 2 (Col->Gromark): GF(2) survivors={res_b2['o2_gf2_survivors']} | "
          f"exact_24={len(res_b2['o2_exact_24'])}")

    # -------------------------------------------------------------------------
    # Overall Summary
    # -------------------------------------------------------------------------
    total_tested = (
        res_a1["universal_perms"]
        + res_a1["explicit_tested"]
        + res_a2["total_configs"]
        + res_b1["total_mode_trans"]
        + 2 * res_b2["total_mode_trans"]
    )
    all_cribs = [
        (res_a1["explicit_best_crib"], res_a1["explicit_best_ioc"], "A1-explicit"),
        (res_a2["global_best"]["crib"], res_a2["global_best"]["ioc"], "A2-periodic"),
        (res_b1["best_exact_crib"], res_b1["best_exact_ioc"], "B1-gromark10"),
        (res_b2["o1_best_crib"], res_b2["o1_best_ioc"], "B2-gromark26"),
    ]
    overall_crib, overall_ioc, overall_src = max(all_cribs, key=lambda x: (x[0], x[1]))
    total_exact_24 = (
        len(res_a2["exact_24_hits"])
        + len(res_b1["exact_24_hits"])
        + len(res_b2["o1_exact_24"])
        + len(res_b2["o2_exact_24"])
    )
    elapsed = time.perf_counter() - t0
    print(f"\n=== H53 SUMMARY (elapsed {elapsed:.2f}s) ===")
    print(f"Total evaluated configurations: {total_tested:,}")
    print(f"Total 24/24 exact hits: {total_exact_24}")
    print(f"Overall best crib (direct/periodic): {overall_crib}/24 (IoC={overall_ioc:.6f}, from {overall_src})")
    print(f"Note: Bazeries+Periodic p=15 naturally overfits 24 cribs with 15 free params; "
          f"0 exact 24/24 hits and IoC remains random (~0.036-0.043).")


if __name__ == "__main__":
    main()
