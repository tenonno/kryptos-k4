"""Experiment H05: Structural, Coordinate-Driven, Gronsfeld, K0-Morse, and Compound Key Models for K4.

Tests three sculpture-specific hypothesis families:
  A. K2 Coordinate & Historical Date Numerical Keys (Gronsfeld / Numeric Vigenere / Beaufort / Variant):
     - Periodic (all phases & constant shifts), 2-digit chunks, progressive (position & cycle),
       cumulative sum, and Gromark-seeded (M=10 and M=26, full-length & 5-digit primers).
  B. K0 Morse Code Strings as Keys / Running Keys / Transposition Keys:
     - Individual K0 strings (periodic, all phases, forward & reversed).
     - Concatenated K0 strings (all 6! = 720 and 5! = 120 permutations, plus E-separated & sliding offsets).
     - Columnar transposition keys derived from K0 strings (standalone and paired with Kryptos keywords).
  C. Compound Multi-Keyword Keys & K3-Style Double Matrix Rotations:
     - Chained/concatenated pairs & triples of 14 Kryptos keywords.
     - Key-plus-key (K1 +/- K2 mod 26) across all pairs & offsets, plus Quagmire IV triples.
     - K3-style double 90-degree matrix rotations on N = 97 (ragged), 98, 99, 100 combined with
       the 14 Kryptos keywords (both Sub->Trans and Trans->Sub orders).
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import time
from typing import Callable

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

N_K4 = len(K4_CIPHERTEXT)
CRIB_POS = tuple(sorted(CRIB_CHARS.keys()))
TOTAL_CRIBS = len(CRIB_POS)

ALPHABETS: tuple[tuple[str, str], ...] = (
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
)
MODES: tuple[str, ...] = ("vigenere", "beaufort", "variant")

# Precomputed integer tables for fast crib screening
ALPH_MAP: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alph)} for name, alph in ALPHABETS
}
CT_INT: dict[str, tuple[int, ...]] = {
    name: tuple(ALPH_MAP[name][ch] for ch in K4_CIPHERTEXT) for name, _ in ALPHABETS
}
CRIB_TARGET: dict[str, tuple[int, ...]] = {
    name: tuple(ALPH_MAP[name][CRIB_CHARS[p]] for p in CRIB_POS) for name, _ in ALPHABETS
}
CT_AT_CRIB: dict[str, tuple[int, ...]] = {
    name: tuple(CT_INT[name][p] for p in CRIB_POS) for name, _ in ALPHABETS
}


class ResultTracker:
    """Tracks tested counts, global best crib match, and top candidates per section."""

    def __init__(self, section: str, top_k: int = 10) -> None:
        self.section = section
        self.top_k = top_k
        self.tested = 0
        self.best_crib = -1
        self.best_ioc_at_best_crib = 0.0
        self.top: list[tuple[int, float, float, str, str]] = []
        self._min_keep = 5  # Store full plaintext once hits >= 5 or beats best

    def consider(
        self,
        crib_hits: int,
        label: str,
        build_plaintext: Callable[[], str],
    ) -> None:
        self.tested += 1
        if crib_hits < self.best_crib and crib_hits < self._min_keep:
            return
        if len(self.top) >= self.top_k and crib_hits < self.top[-1][0]:
            return

        pt = build_plaintext()
        # Sanity check against canonical check_cribs
        verified_hits, _ = check_cribs(pt)
        assert verified_hits == crib_hits, (
            f"Crib mismatch for {label}: fast={crib_hits}, verified={verified_hits}"
        )
        ioc = index_of_coincidence(pt)
        ll = monogram_log_likelihood(pt)

        if crib_hits > self.best_crib:
            self.best_crib = crib_hits
            self.best_ioc_at_best_crib = ioc
        elif crib_hits == self.best_crib and ioc > self.best_ioc_at_best_crib:
            self.best_ioc_at_best_crib = ioc

        self.top.append((crib_hits, ioc, ll, label, pt))
        self.top.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        if len(self.top) > self.top_k:
            self.top = self.top[: self.top_k]
            self._min_keep = max(self._min_keep, self.top[-1][0])


def decrypt_from_keystream(
    ct_vals: tuple[int, ...],
    key_vals: list[int] | tuple[int, ...],
    alphabet: str,
    mode: str,
) -> str:
    if mode == "vigenere":
        return "".join(alphabet[(ct_vals[i] - key_vals[i]) % 26] for i in range(N_K4))
    if mode == "beaufort":
        return "".join(alphabet[(key_vals[i] - ct_vals[i]) % 26] for i in range(N_K4))
    return "".join(alphabet[(ct_vals[i] + key_vals[i]) % 26] for i in range(N_K4))


def score_keystream_6modes(
    key_vals: list[int] | tuple[int, ...],
    label_prefix: str,
    tracker: ResultTracker,
) -> None:
    """Evaluate a 97-element mod-26 keystream across all 6 (STD/KRYPTOS x Vig/Beau/Var) modes."""
    k_crib = [key_vals[p] for p in CRIB_POS]
    for alph_name, alphabet in ALPHABETS:
        ct_c = CT_AT_CRIB[alph_name]
        tgt = CRIB_TARGET[alph_name]
        ct_full = CT_INT[alph_name]

        # Vigenere: (c - k) % 26 == p
        hits_v = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_crib[j]) % 26 == tgt[j])
        tracker.consider(
            hits_v,
            f"{label_prefix} [{alph_name}/vig]",
            lambda c=ct_full, k=key_vals, a=alphabet: decrypt_from_keystream(c, k, a, "vigenere"),
        )

        # Beaufort: (k - c) % 26 == p
        hits_b = sum(1 for j in range(TOTAL_CRIBS) if (k_crib[j] - ct_c[j]) % 26 == tgt[j])
        tracker.consider(
            hits_b,
            f"{label_prefix} [{alph_name}/beau]",
            lambda c=ct_full, k=key_vals, a=alphabet: decrypt_from_keystream(c, k, a, "beaufort"),
        )

        # Variant Beaufort: (c + k) % 26 == p
        hits_r = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] + k_crib[j]) % 26 == tgt[j])
        tracker.consider(
            hits_r,
            f"{label_prefix} [{alph_name}/var]",
            lambda c=ct_full, k=key_vals, a=alphabet: decrypt_from_keystream(c, k, a, "variant"),
        )


def score_keystream_custom_alphabet(
    key_vals: list[int] | tuple[int, ...],
    alph_name: str,
    alphabet: str,
    label_prefix: str,
    tracker: ResultTracker,
) -> None:
    """Evaluate a 97-element keystream on a custom keyed alphabet across Vig/Beau/Var."""
    amap = {ch: i for i, ch in enumerate(alphabet)}
    ct_full = tuple(amap[ch] for ch in K4_CIPHERTEXT)
    ct_c = tuple(ct_full[p] for p in CRIB_POS)
    tgt = tuple(amap[CRIB_CHARS[p]] for p in CRIB_POS)
    k_crib = [key_vals[p] for p in CRIB_POS]

    for mode in MODES:
        if mode == "vigenere":
            hits = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_crib[j]) % 26 == tgt[j])
        elif mode == "beaufort":
            hits = sum(1 for j in range(TOTAL_CRIBS) if (k_crib[j] - ct_c[j]) % 26 == tgt[j])
        else:
            hits = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] + k_crib[j]) % 26 == tgt[j])
        tracker.consider(
            hits,
            f"{label_prefix} [{alph_name}/{mode[:3]}]",
            lambda c=ct_full, k=key_vals, a=alphabet, m=mode: decrypt_from_keystream(c, k, a, m),
        )


# =============================================================================
# PART A: K2 Coordinates & Historical Dates (Gronsfeld / Progressive / Gromark)
# =============================================================================

COORD_DIGITS: dict[str, str] = {
    "K2_38576577844": "38576577844",
    "K2_3857065770844": "3857065770844",
    "K2_385765": "385765",
    "K2_77844": "77844",
    "K2_3857650770844": "3857650770844",
    "K2_385765770844": "385765770844",
    "K2_385706577844": "385706577844",
    "K2_77844385765": "77844385765",
    "K2_7708443857065": "7708443857065",
}

DATE_DIGITS: dict[str, str] = {
    "DATE_19901103_Kryptos": "19901103",
    "DATE_19891109_BerlinWall": "19891109",
    "DATE_19221126_CarterTomb": "19221126",
    "DATE_19901003_Reunification": "19901003",
    "DATE_11031990_US": "11031990",
    "DATE_03111990_EU": "03111990",
    "DATE_11091989_US": "11091989",
    "DATE_09111989_EU": "09111989",
    "DATE_11261922_US": "11261922",
    "DATE_26111922_EU": "26111922",
    "DATE_10031990_US": "10031990",
    "DATE_03101990_EU": "03101990",
}

NUMERIC_TUPLES: dict[str, tuple[int, ...]] = {
    "TUP_38_57_6_5_77_8_44": (38, 57, 6, 5, 77, 8, 44),
    "TUP_38_57_65_77_8_44": (38, 57, 65, 77, 8, 44),
    "TUP_38_57_6_5_77_84_4": (38, 57, 6, 5, 77, 84, 4),
    "TUP_19_90_11_03": (19, 90, 11, 3),
    "TUP_19_89_11_09": (19, 89, 11, 9),
    "TUP_19_22_11_26": (19, 22, 11, 26),
    "TUP_19_90_10_03": (19, 90, 10, 3),
}


def generate_gromark(primer: list[int], modulus: int, rule: str = "adj") -> list[int]:
    """Generate a 97-element Gromark / lagged-Fibonacci keystream from `primer`."""
    L = len(primer)
    seq = [x % modulus for x in primer]
    if rule == "adj":
        # Standard Gromark: g[i] = (g[i-L] + g[i-L+1]) % M
        while len(seq) < N_K4:
            seq.append((seq[-L] + seq[-L + 1]) % modulus)
    elif rule == "ends":
        # Lagged Fibonacci: g[i] = (g[i-L] + g[i-1]) % M
        while len(seq) < N_K4:
            seq.append((seq[-L] + seq[-1]) % modulus)
    return seq[:N_K4]


def run_part_a() -> ResultTracker:
    tracker = ResultTracker("A: Coordinates / Dates / Gronsfeld / Gromark")
    all_digits: dict[str, list[int]] = {}
    for name, s in {**COORD_DIGITS, **DATE_DIGITS}.items():
        all_digits[name] = [int(c) for c in s]
        rev = s[::-1]
        if rev != s:
            all_digits[f"{name}_rev"] = [int(c) for c in rev]

    # A1: Periodic Gronsfeld / Numeric Polyalphabetic (all phases & constant shifts 0..25)
    for name, digs in all_digits.items():
        L = len(digs)
        for phase in range(L):
            base = [digs[(i + phase) % L] for i in range(N_K4)]
            for off in range(26):
                ks = [(v + off) % 26 for v in base]
                score_keystream_6modes(ks, f"A1_per:{name}:ph={phase}:off={off}", tracker)

    for name, tup in NUMERIC_TUPLES.items():
        L = len(tup)
        for phase in range(L):
            base = [tup[(i + phase) % L] % 26 for i in range(N_K4)]
            for off in range(26):
                ks = [(v + off) % 26 for v in base]
                score_keystream_6modes(ks, f"A1_tup:{name}:ph={phase}:off={off}", tracker)

    # A2: Progressive (position-progressive, cycle-progressive, cumulative sum)
    for name, digs in all_digits.items():
        L = len(digs)
        for step in range(1, 26):
            # Position-progressive
            ks_pos = [(digs[i % L] + step * i) % 26 for i in range(N_K4)]
            score_keystream_6modes(ks_pos, f"A2_posprog:{name}:step={step}", tracker)
            # Cycle-progressive
            ks_cyc = [(digs[i % L] + step * (i // L)) % 26 for i in range(N_K4)]
            score_keystream_6modes(ks_cyc, f"A2_cycprog:{name}:step={step}", tracker)

        # Cumulative sums (mod 10 and mod 26)
        for mod in (10, 26):
            acc = 0
            csum = []
            for i in range(N_K4):
                acc = (acc + digs[i % L]) % mod
                csum.append(acc)
            for off in range(26):
                ks = [(v + off) % 26 for v in csum]
                score_keystream_6modes(ks, f"A2_cumsum:{name}:m={mod}:off={off}", tracker)

    # A3: Gromark-seeded versions (full primer + all 5-digit windows)
    extra_alphabets = [
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
        ("YAR", make_keyed_alphabet("YAR")),
        ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
    ]
    seen_primers: set[tuple[int, ...]] = set()
    primers_to_test: list[tuple[str, list[int]]] = []
    for name, digs in all_digits.items():
        t_full = tuple(digs)
        if t_full not in seen_primers:
            seen_primers.add(t_full)
            primers_to_test.append((name, digs))
        if len(digs) >= 5:
            for start in range(len(digs) - 4):
                sub = digs[start : start + 5]
                t_sub = tuple(sub)
                if t_sub not in seen_primers:
                    seen_primers.add(t_sub)
                    primers_to_test.append((f"{name}[{start}:{start+5}]", sub))

    for pname, primer in primers_to_test:
        for mod in (10, 26):
            for rule in ("adj", "ends"):
                ks_base = generate_gromark(primer, mod, rule)
                # All 26 constant offsets on STD & KRYPTOS
                for off in range(26):
                    ks = [(v + off) % 26 for v in ks_base]
                    score_keystream_6modes(
                        ks, f"A3_gromark:{pname}:m={mod}:{rule}:off={off}", tracker
                    )
                # Also direct (off=0) on keyed alphabets
                for aname, alph in extra_alphabets:
                    score_keystream_custom_alphabet(
                        ks_base, aname, alph, f"A3_gromark:{pname}:m={mod}:{rule}", tracker
                    )

    # A4: K2 Coordinate / Date numeric keys combined with Kryptos keywords (additive/subtractive)
    #     and used as numeric columnar transposition keys (+ Kryptos keywords)
    core_num_keys = {
        "38576577844": [int(c) for c in "38576577844"],
        "3857065770844": [int(c) for c in "3857065770844"],
        "385765": [int(c) for c in "385765"],
        "77844": [int(c) for c in "77844"],
        "3857650770844": [int(c) for c in "3857650770844"],
        "19901103": [int(c) for c in "19901103"],
        "19891109": [int(c) for c in "19891109"],
        "19221126": [int(c) for c in "19221126"],
        "19901003": [int(c) for c in "19901003"],
    }
    for cname, digs in core_num_keys.items():
        Ld = len(digs)
        for kw in KRYPTOS_KEYWORDS:
            Lk = len(kw)
            for alph_name, alphabet in ALPHABETS:
                kv = key_string_to_vals(kw, alph_name)
                ct_c = CT_AT_CRIB[alph_name]
                tgt = CRIB_TARGET[alph_name]
                ct_full = CT_INT[alph_name]
                for sign, stag in ((1, "+"), (-1, "-")):
                    k_crib = [(kv[p % Lk] + sign * digs[p % Ld]) % 26 for p in CRIB_POS]
                    hv = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_crib[j]) % 26 == tgt[j])
                    tracker.consider(
                        hv,
                        f"A4_numkw:{kw}{stag}{cname} [{alph_name}/vig]",
                        lambda c=ct_full, k=kv, lk=Lk, d=digs, ld=Ld, s=sign, a=alphabet: decrypt_from_keystream(
                            c, [(k[i % lk] + s * d[i % ld]) % 26 for i in range(N_K4)], a, "vigenere"
                        ),
                    )
                    hb = sum(1 for j in range(TOTAL_CRIBS) if (k_crib[j] - ct_c[j]) % 26 == tgt[j])
                    tracker.consider(
                        hb,
                        f"A4_numkw:{kw}{stag}{cname} [{alph_name}/beau]",
                        lambda c=ct_full, k=kv, lk=Lk, d=digs, ld=Ld, s=sign, a=alphabet: decrypt_from_keystream(
                            c, [(k[i % lk] + s * d[i % ld]) % 26 for i in range(N_K4)], a, "beaufort"
                        ),
                    )
                    hr = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] + k_crib[j]) % 26 == tgt[j])
                    tracker.consider(
                        hr,
                        f"A4_numkw:{kw}{stag}{cname} [{alph_name}/var]",
                        lambda c=ct_full, k=kv, lk=Lk, d=digs, ld=Ld, s=sign, a=alphabet: decrypt_from_keystream(
                            c, [(k[i % lk] + s * d[i % ld]) % 26 for i in range(N_K4)], a, "variant"
                        ),
                    )

    # Numeric columnar transpositions from coordinates & dates
    seen_num_perms: set[tuple[int, ...]] = set()
    num_trans_perms: list[tuple[str, tuple[int, ...]]] = []
    for cname in core_num_keys:
        for plabel, perm in columnar_perms(cname):
            if perm not in seen_num_perms:
                seen_num_perms.add(perm)
                num_trans_perms.append((plabel, perm))
    eval_perm_with_keywords(num_trans_perms, KRYPTOS_KEYWORDS, tracker, "A4_numtrans")

    return tracker


# =============================================================================
# PART B: K0 Morse Code Strings (Periodic / Running Keys / Transposition Keys)
# =============================================================================

K0_CORE: tuple[str, ...] = (
    "VIRTUALLYINVISIBLE",
    "SHADOWFORCES",
    "LUCIDMEMORY",
    "TISYOURPOSITION",
    "DIGETALINTERPRETATU",
    "SOSRQ",
)

K0_EXTRAS: tuple[str, ...] = (
    "DIGITALINTERPRETATION",
    "VIRTUALLY",
    "INVISIBLE",
    "SHADOW",
    "FORCES",
    "LUCID",
    "MEMORY",
    "POSITION",
    "TISYOUR",
    "DIGETAL",
    "INTERPRETATU",
    "SOS",
    "RQ",
)

KRYPTOS_KEYWORDS: tuple[str, ...] = (
    "PALIMPSEST",
    "ABSCISSA",
    "KRYPTOS",
    "YAR",
    "RAY",
    "HILL",
    "LAYERTWO",
    "BERLIN",
    "CLOCK",
    "EAST",
    "NORTHEAST",
    "SHADOW",
    "LIGHT",
    "MENGENLEHREUHR",
)


def key_string_to_vals(key_str: str, alph_name: str) -> list[int]:
    amap = ALPH_MAP[alph_name]
    return [amap[c] for c in key_str]


def score_word_periodic(word: str, label_prefix: str, tracker: ResultTracker, all_phases: bool = True) -> None:
    """Score a keyword string repeated periodically across all 6 modes."""
    L = len(word)
    phases = range(L) if all_phases else (0,)
    for alph_name, alphabet in ALPHABETS:
        wvals = key_string_to_vals(word, alph_name)
        ct_c = CT_AT_CRIB[alph_name]
        tgt = CRIB_TARGET[alph_name]
        ct_full = CT_INT[alph_name]
        for ph in phases:
            k_crib = [wvals[(p + ph) % L] for p in CRIB_POS]
            # Vig
            hv = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_crib[j]) % 26 == tgt[j])
            tracker.consider(
                hv,
                f"{label_prefix}:ph={ph} [{alph_name}/vig]",
                lambda c=ct_full, w=wvals, p=ph, l=L, a=alphabet: decrypt_from_keystream(
                    c, [w[(i + p) % l] for i in range(N_K4)], a, "vigenere"
                ),
            )
            # Beau
            hb = sum(1 for j in range(TOTAL_CRIBS) if (k_crib[j] - ct_c[j]) % 26 == tgt[j])
            tracker.consider(
                hb,
                f"{label_prefix}:ph={ph} [{alph_name}/beau]",
                lambda c=ct_full, w=wvals, p=ph, l=L, a=alphabet: decrypt_from_keystream(
                    c, [w[(i + p) % l] for i in range(N_K4)], a, "beaufort"
                ),
            )
            # Var
            hr = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] + k_crib[j]) % 26 == tgt[j])
            tracker.consider(
                hr,
                f"{label_prefix}:ph={ph} [{alph_name}/var]",
                lambda c=ct_full, w=wvals, p=ph, l=L, a=alphabet: decrypt_from_keystream(
                    c, [w[(i + p) % l] for i in range(N_K4)], a, "variant"
                ),
            )


def columnar_key_order(keyword: str, reverse_ties: bool = False) -> list[int]:
    """Return column read order (list of column indices sorted by keyword letter)."""
    if not reverse_ties:
        return [idx for idx, _ in sorted(enumerate(keyword), key=lambda x: (x[1], x[0]))]
    return [idx for idx, _ in sorted(enumerate(keyword), key=lambda x: (x[1], -x[0]))]


def columnar_perms(keyword: str, n: int = N_K4) -> list[tuple[str, tuple[int, ...]]]:
    """Return (label, perm) where output[i] = input[perm[i]] for columnar decrypt/encrypt."""
    w = len(keyword)
    if w < 2 or w >= n:
        return []
    out: list[tuple[str, tuple[int, ...]]] = []
    full_rows, rem = divmod(n, w)
    for rev_ties, tag in ((False, "std"), (True, "revtie")):
        order = columnar_key_order(keyword, reverse_ties=rev_ties)
        # Encryption: write row-wise into grid, read columns in `order`.
        # Forward perm `enc_perm`: ct[pos] = pt[enc_perm[pos]]
        enc_perm: list[int] = []
        for col in order:
            col_len = full_rows + (1 if col < rem else 0)
            for r in range(col_len):
                enc_perm.append(r * w + col)
        # Inverse perm (standard decrypt): pt[i] = ct[inv_perm[i]]
        inv_perm = [0] * n
        for ct_pos, pt_pos in enumerate(enc_perm):
            inv_perm[pt_pos] = ct_pos
        out.append((f"col_dec:{keyword}:{tag}", tuple(inv_perm)))
        out.append((f"col_enc:{keyword}:{tag}", tuple(enc_perm)))
    return out


def eval_perm_with_keywords(
    perms: list[tuple[str, tuple[int, ...]]],
    keywords: tuple[str, ...],
    tracker: ResultTracker,
    prefix: str,
) -> None:
    """Evaluate a list of 97-element permutations standalone and with keywords (both orders)."""
    # Precompute keyword value arrays for STD & KRYPTOS
    kw_vals: dict[tuple[str, str], tuple[int, ...]] = {}
    for alph_name, _ in ALPHABETS:
        for kw in keywords:
            vals = key_string_to_vals(kw, alph_name)
            L = len(vals)
            kw_vals[(alph_name, kw)] = tuple(vals[i % L] for i in range(N_K4))

    for plabel, perm in perms:
        # 1. Pure transposition (no substitution)
        hits_pure = sum(
            1 for p in CRIB_POS if K4_CIPHERTEXT[perm[p]] == CRIB_CHARS[p]
        )
        tracker.consider(
            hits_pure,
            f"{prefix}:{plabel} [pure_trans]",
            lambda pr=perm: "".join(K4_CIPHERTEXT[pr[i]] for i in range(N_K4)),
        )

        # 2. Combined with keywords (Sub->Trans and Trans->Sub)
        src_crib = [perm[p] for p in CRIB_POS]
        for alph_name, alphabet in ALPHABETS:
            ct_full = CT_INT[alph_name]
            ct_src = [ct_full[s] for s in src_crib]
            tgt = CRIB_TARGET[alph_name]

            for kw in keywords:
                k_full = kw_vals[(alph_name, kw)]
                # Order 1: InvTrans -> SubDecrypt (PT[p] = sub_dec(CT[perm[p]], K[p]))
                k_at_p = [k_full[p] for p in CRIB_POS]
                # Order 2: SubDecrypt -> InvTrans (PT[p] = sub_dec(CT[perm[p]], K[perm[p]]))
                k_at_src = [k_full[s] for s in src_crib]

                # Order 1
                hv1 = sum(1 for j in range(TOTAL_CRIBS) if (ct_src[j] - k_at_p[j]) % 26 == tgt[j])
                tracker.consider(
                    hv1,
                    f"{prefix}:{plabel}+InvT_Sub:{kw} [{alph_name}/vig]",
                    lambda pr=perm, c=ct_full, k=k_full, a=alphabet: "".join(
                        a[(c[pr[i]] - k[i]) % 26] for i in range(N_K4)
                    ),
                )
                hb1 = sum(1 for j in range(TOTAL_CRIBS) if (k_at_p[j] - ct_src[j]) % 26 == tgt[j])
                tracker.consider(
                    hb1,
                    f"{prefix}:{plabel}+InvT_Sub:{kw} [{alph_name}/beau]",
                    lambda pr=perm, c=ct_full, k=k_full, a=alphabet: "".join(
                        a[(k[i] - c[pr[i]]) % 26] for i in range(N_K4)
                    ),
                )
                hr1 = sum(1 for j in range(TOTAL_CRIBS) if (ct_src[j] + k_at_p[j]) % 26 == tgt[j])
                tracker.consider(
                    hr1,
                    f"{prefix}:{plabel}+InvT_Sub:{kw} [{alph_name}/var]",
                    lambda pr=perm, c=ct_full, k=k_full, a=alphabet: "".join(
                        a[(c[pr[i]] + k[i]) % 26] for i in range(N_K4)
                    ),
                )

                # Order 2
                hv2 = sum(1 for j in range(TOTAL_CRIBS) if (ct_src[j] - k_at_src[j]) % 26 == tgt[j])
                tracker.consider(
                    hv2,
                    f"{prefix}:{plabel}+Sub_InvT:{kw} [{alph_name}/vig]",
                    lambda pr=perm, c=ct_full, k=k_full, a=alphabet: "".join(
                        a[(c[pr[i]] - k[pr[i]]) % 26] for i in range(N_K4)
                    ),
                )
                hb2 = sum(1 for j in range(TOTAL_CRIBS) if (k_at_src[j] - ct_src[j]) % 26 == tgt[j])
                tracker.consider(
                    hb2,
                    f"{prefix}:{plabel}+Sub_InvT:{kw} [{alph_name}/beau]",
                    lambda pr=perm, c=ct_full, k=k_full, a=alphabet: "".join(
                        a[(k[pr[i]] - c[pr[i]]) % 26] for i in range(N_K4)
                    ),
                )
                hr2 = sum(1 for j in range(TOTAL_CRIBS) if (ct_src[j] + k_at_src[j]) % 26 == tgt[j])
                tracker.consider(
                    hr2,
                    f"{prefix}:{plabel}+Sub_InvT:{kw} [{alph_name}/var]",
                    lambda pr=perm, c=ct_full, k=k_full, a=alphabet: "".join(
                        a[(c[pr[i]] + k[pr[i]]) % 26] for i in range(N_K4)
                    ),
                )


def run_part_b() -> ResultTracker:
    tracker = ResultTracker("B: K0 Morse Strings (Keys / Running Keys / Transposition)")

    # B1: Individual K0 strings as periodic keys (all phases, forward & reversed)
    for w in K0_CORE + K0_EXTRAS:
        score_word_periodic(w, f"B1_k0:{w}", tracker, all_phases=True)
        rev = w[::-1]
        if rev != w:
            score_word_periodic(rev, f"B1_k0:{w}_rev", tracker, all_phases=True)

    # B2: Concatenated K0 strings as running keys
    # All 6! = 720 permutations of the 6 core strings (no sep and with "EE" / "EEE" E-separators)
    for sep_name, sep in (("nosep", ""), ("EE", "EE"), ("EEE", "EEE")):
        for perm_words in itertools.permutations(K0_CORE):
            joined = sep.join(perm_words)
            short_tag = "".join(w[0] for w in perm_words)
            score_word_periodic(joined, f"B2_perm6_{sep_name}:{short_tag}", tracker, all_phases=False)

    # All 5! = 120 permutations of the 5 long strings (without SOSRQ)
    long5 = K0_CORE[:5]
    for sep_name, sep in (("nosep", ""), ("EEE", "EEE"), ("EEEEE", "EEEEE")):
        for perm_words in itertools.permutations(long5):
            joined = sep.join(perm_words)
            short_tag = "".join(w[0] for w in perm_words)
            score_word_periodic(joined, f"B2_perm5_{sep_name}:{short_tag}", tracker, all_phases=False)

    # Canonical K0 orders with ALL sliding offsets (0..len-1)
    canonical_streams = [
        ("canon_fwd", "".join(K0_CORE)),
        ("canon_rev", "".join(K0_CORE[::-1])),
        ("canon_ee", "EE".join(K0_CORE)),
        ("canon_eee", "EEE".join(K0_CORE)),
        ("canon_k0_actual", "EEVIRTUALLYEEEEEINVISIBLEEEDIGETALEEEINTERPRETATUEESHADOWEEFORCESEEEEELUCIDEEEMEMORYEETISYOUREEPOSITIONEESOSRQ"),
        ("canon_long5_fwd", "".join(long5)),
    ]
    for cname, stream in canonical_streams:
        score_word_periodic(stream, f"B2_slide:{cname}", tracker, all_phases=True)

    # B3: K0 strings as columnar transposition keys (+ Kryptos keywords)
    seen_perms: set[tuple[int, ...]] = set()
    k0_trans_perms: list[tuple[str, tuple[int, ...]]] = []
    for kw in K0_CORE + K0_EXTRAS:
        for plabel, perm in columnar_perms(kw):
            if perm not in seen_perms:
                seen_perms.add(perm)
                k0_trans_perms.append((plabel, perm))
    eval_perm_with_keywords(k0_trans_perms, KRYPTOS_KEYWORDS, tracker, "B3_k0trans")

    return tracker


# =============================================================================
# PART C: Compound Multi-Keyword Keys & K3-Style Double Matrix Rotations
# =============================================================================

def rotate_grid_cw(grid: list[list[int | None]]) -> list[list[int | None]]:
    rows = len(grid)
    cols = len(grid[0])
    return [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]


def rotate_grid_ccw(grid: list[list[int | None]]) -> list[list[int | None]]:
    rows = len(grid)
    cols = len(grid[0])
    return [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]


def k3_double_rotation_perm_padded(
    n_total: int,
    r1: int,
    c1: int,
    d1: str,
    r2: int,
    c2: int,
    d2: str,
    pad_front: bool,
) -> tuple[int, ...]:
    """K3-style double 90-degree matrix rotation on padded length n_total >= 97."""
    pad_len = n_total - N_K4
    if pad_front:
        items: list[int | None] = [None] * pad_len + list(range(N_K4))
    else:
        items = list(range(N_K4)) + [None] * pad_len

    g1 = [items[r * c1 : (r + 1) * c1] for r in range(r1)]
    g1_rot = rotate_grid_cw(g1) if d1 == "CW" else rotate_grid_ccw(g1)
    mid = [cell for row in g1_rot for cell in row]

    g2 = [mid[r * c2 : (r + 1) * c2] for r in range(r2)]
    g2_rot = rotate_grid_cw(g2) if d2 == "CW" else rotate_grid_ccw(g2)
    final_items = [cell for row in g2_rot for cell in row if cell is not None]
    assert len(final_items) == N_K4
    return tuple(final_items)


def k3_double_rotation_perm_ragged(w1: int, d1: str, w2: int, d2: str) -> tuple[int, ...]:
    """K3-style double 90-degree rotation on 97-char ragged grids (skipping empty tail cells)."""
    def single_ragged(seq: list[int], w: int, direction: str) -> list[int]:
        rows = math.ceil(len(seq) / w)
        grid: list[list[int | None]] = []
        idx = 0
        for _ in range(rows):
            row: list[int | None] = []
            for _ in range(w):
                if idx < len(seq):
                    row.append(seq[idx])
                    idx += 1
                else:
                    row.append(None)
            grid.append(row)
        rot = rotate_grid_cw(grid) if direction == "CW" else rotate_grid_ccw(grid)
        return [cell for r in rot for cell in r if cell is not None]

    mid = single_ragged(list(range(N_K4)), w1, d1)
    fin = single_ragged(mid, w2, d2)
    assert len(fin) == N_K4
    return tuple(fin)


def build_k3_rotation_perms() -> list[tuple[str, tuple[int, ...]]]:
    """Build deduplicated K3-style double matrix rotation permutations for N=97, 98, 99, 100."""
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[str, tuple[int, ...]]] = []

    def add_perm(label: str, perm: tuple[int, ...]) -> None:
        if perm not in seen:
            seen.add(perm)
            perms.append((label, perm))
        inv = [0] * N_K4
        for i, src in enumerate(perm):
            inv[src] = i
        inv_t = tuple(inv)
        if inv_t not in seen:
            seen.add(inv_t)
            perms.append((f"{label}_inv", inv_t))

    # Composite padded lengths 98, 99, 100
    shapes_by_n: dict[int, list[tuple[int, int]]] = {
        98: [(2, 49), (49, 2), (7, 14), (14, 7)],
        99: [(3, 33), (33, 3), (9, 11), (11, 9)],
        100: [(2, 50), (50, 2), (4, 25), (25, 4), (5, 20), (20, 5), (10, 10)],
    }
    for n_tot, shapes in shapes_by_n.items():
        for (r1, c1) in shapes:
            for (r2, c2) in shapes:
                for d1 in ("CW", "CCW"):
                    for d2 in ("CW", "CCW"):
                        for pad_front, ptag in ((False, "end"), (True, "front")):
                            p = k3_double_rotation_perm_padded(
                                n_tot, r1, c1, d1, r2, c2, d2, pad_front
                            )
                            add_perm(f"N{n_tot}_{r1}x{c1}{d1}_{r2}x{c2}{d2}_{ptag}", p)

    # Prime length 97 ragged grids
    widths = (7, 8, 9, 10, 11, 12, 13, 14)
    for w1 in widths:
        for w2 in widths:
            for d1 in ("CW", "CCW"):
                for d2 in ("CW", "CCW"):
                    p = k3_double_rotation_perm_ragged(w1, d1, w2, d2)
                    add_perm(f"N97_w{w1}{d1}_w{w2}{d2}", p)

    return perms


def run_part_c() -> ResultTracker:
    tracker = ResultTracker("C: Compound Multi-Keyword & K3 Double Rotations")

    # C1: Chained / concatenated keyword pairs (14 x 14 = 196) & notable triples
    for kw1 in KRYPTOS_KEYWORDS:
        for kw2 in KRYPTOS_KEYWORDS:
            if kw1 == kw2:
                continue
            combo = kw1 + kw2
            score_word_periodic(combo, f"C1_chain:{kw1}+{kw2}", tracker, all_phases=True)

    triples = [
        ("PALIMPSEST", "ABSCISSA", "KRYPTOS"),
        ("KRYPTOS", "PALIMPSEST", "ABSCISSA"),
        ("ABSCISSA", "PALIMPSEST", "KRYPTOS"),
        ("YAR", "HILL", "KRYPTOS"),
        ("RAY", "HILL", "KRYPTOS"),
        ("YAR", "RAY", "HILL"),
        ("BERLIN", "CLOCK", "KRYPTOS"),
        ("EAST", "NORTHEAST", "BERLIN"),
        ("SHADOW", "LIGHT", "KRYPTOS"),
        ("LAYERTWO", "PALIMPSEST", "ABSCISSA"),
        ("KRYPTOS", "BERLIN", "CLOCK"),
        ("MENGENLEHREUHR", "BERLIN", "CLOCK"),
    ]
    for t in triples:
        score_word_periodic("".join(t), f"C1_triple:{'+'.join(t)}", tracker, all_phases=True)

    # C2: Key-plus-key (K1 + K2 mod 26 and K1 - K2 mod 26) for all pairs & offsets of K2
    for alph_name, alphabet in ALPHABETS:
        ct_c = CT_AT_CRIB[alph_name]
        tgt = CRIB_TARGET[alph_name]
        ct_full = CT_INT[alph_name]
        kvals = {kw: key_string_to_vals(kw, alph_name) for kw in KRYPTOS_KEYWORDS}

        for i1, kw1 in enumerate(KRYPTOS_KEYWORDS):
            v1 = kvals[kw1]
            L1 = len(v1)
            k1_crib = [v1[p % L1] for p in CRIB_POS]
            for i2, kw2 in enumerate(KRYPTOS_KEYWORDS):
                v2 = kvals[kw2]
                L2 = len(v2)
                for off in range(L2):
                    k2_crib = [v2[(p + off) % L2] for p in CRIB_POS]
                    # Addition (only i1 <= i2 to avoid duplicates for off=0, but keep all for off>0)
                    if i1 <= i2 or off > 0:
                        k_add = [(k1_crib[j] + k2_crib[j]) % 26 for j in range(TOTAL_CRIBS)]
                        hv = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_add[j]) % 26 == tgt[j])
                        tracker.consider(
                            hv,
                            f"C2_add:{kw1}+{kw2}(off={off}) [{alph_name}/vig]",
                            lambda c=ct_full, a1=v1, l1=L1, a2=v2, l2=L2, o=off, al=alphabet: decrypt_from_keystream(
                                c, [(a1[i % l1] + a2[(i + o) % l2]) % 26 for i in range(N_K4)], al, "vigenere"
                            ),
                        )
                        hb = sum(1 for j in range(TOTAL_CRIBS) if (k_add[j] - ct_c[j]) % 26 == tgt[j])
                        tracker.consider(
                            hb,
                            f"C2_add:{kw1}+{kw2}(off={off}) [{alph_name}/beau]",
                            lambda c=ct_full, a1=v1, l1=L1, a2=v2, l2=L2, o=off, al=alphabet: decrypt_from_keystream(
                                c, [(a1[i % l1] + a2[(i + o) % l2]) % 26 for i in range(N_K4)], al, "beaufort"
                            ),
                        )
                        hr = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] + k_add[j]) % 26 == tgt[j])
                        tracker.consider(
                            hr,
                            f"C2_add:{kw1}+{kw2}(off={off}) [{alph_name}/var]",
                            lambda c=ct_full, a1=v1, l1=L1, a2=v2, l2=L2, o=off, al=alphabet: decrypt_from_keystream(
                                c, [(a1[i % l1] + a2[(i + o) % l2]) % 26 for i in range(N_K4)], al, "variant"
                            ),
                        )
                    # Subtraction (K1 - K2)
                    k_sub = [(k1_crib[j] - k2_crib[j]) % 26 for j in range(TOTAL_CRIBS)]
                    hv = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_sub[j]) % 26 == tgt[j])
                    tracker.consider(
                        hv,
                        f"C2_sub:{kw1}-{kw2}(off={off}) [{alph_name}/vig]",
                        lambda c=ct_full, a1=v1, l1=L1, a2=v2, l2=L2, o=off, al=alphabet: decrypt_from_keystream(
                            c, [(a1[i % l1] - a2[(i + o) % l2]) % 26 for i in range(N_K4)], al, "vigenere"
                        ),
                    )
                    hb = sum(1 for j in range(TOTAL_CRIBS) if (k_sub[j] - ct_c[j]) % 26 == tgt[j])
                    tracker.consider(
                        hb,
                        f"C2_sub:{kw1}-{kw2}(off={off}) [{alph_name}/beau]",
                        lambda c=ct_full, a1=v1, l1=L1, a2=v2, l2=L2, o=off, al=alphabet: decrypt_from_keystream(
                            c, [(a1[i % l1] - a2[(i + o) % l2]) % 26 for i in range(N_K4)], al, "beaufort"
                        ),
                    )
                    hr = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] + k_sub[j]) % 26 == tgt[j])
                    tracker.consider(
                        hr,
                        f"C2_sub:{kw1}-{kw2}(off={off}) [{alph_name}/var]",
                        lambda c=ct_full, a1=v1, l1=L1, a2=v2, l2=L2, o=off, al=alphabet: decrypt_from_keystream(
                            c, [(a1[i % l1] - a2[(i + o) % l2]) % 26 for i in range(N_K4)], al, "variant"
                        ),
                    )

    # C2b: Quagmire IV style (keyed PT alphabet, keyed CT alphabet, indicator keyword)
    q4_words = ("KRYPTOS", "PALIMPSEST", "ABSCISSA", "YAR", "HILL", "LAYERTWO", "BERLIN", "CLOCK")
    q4_alphs = {w: make_keyed_alphabet(w) for w in q4_words}
    q4_maps = {w: {ch: i for i, ch in enumerate(alph)} for w, alph in q4_alphs.items()}
    for w_pt in q4_words:
        pt_alph = q4_alphs[w_pt]
        pt_map = q4_maps[w_pt]
        tgt = tuple(pt_map[CRIB_CHARS[p]] for p in CRIB_POS)
        for w_ct in q4_words:
            ct_map = q4_maps[w_ct]
            ct_full = tuple(ct_map[ch] for ch in K4_CIPHERTEXT)
            ct_c = tuple(ct_full[p] for p in CRIB_POS)
            for w_key in q4_words:
                k_vals = [ct_map[ch] for ch in w_key]
                L = len(k_vals)
                k_c = [k_vals[p % L] for p in CRIB_POS]
                hv = sum(1 for j in range(TOTAL_CRIBS) if (ct_c[j] - k_c[j]) % 26 == tgt[j])
                tracker.consider(
                    hv,
                    f"C2_q4:pt={w_pt},ct={w_ct},key={w_key} [vig]",
                    lambda c=ct_full, kv=k_vals, l=L, pa=pt_alph: "".join(
                        pa[(c[i] - kv[i % l]) % 26] for i in range(N_K4)
                    ),
                )
                hb = sum(1 for j in range(TOTAL_CRIBS) if (k_c[j] - ct_c[j]) % 26 == tgt[j])
                tracker.consider(
                    hb,
                    f"C2_q4:pt={w_pt},ct={w_ct},key={w_key} [beau]",
                    lambda c=ct_full, kv=k_vals, l=L, pa=pt_alph: "".join(
                        pa[(kv[i % l] - c[i]) % 26] for i in range(N_K4)
                    ),
                )

    # C3: K3-style double matrix rotations on 97/98/99/100 + 14 Kryptos keywords
    k3_perms = build_k3_rotation_perms()
    print(f"  [C3] Built {len(k3_perms)} unique K3-style double rotation permutations (N=97/98/99/100).")
    eval_perm_with_keywords(k3_perms, KRYPTOS_KEYWORDS, tracker, "C3_k3rot")

    return tracker


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H05: Structural / Coordinate / Gronsfeld / K0-Morse / Compound Keys")
    print("=" * 78)

    ta = time.perf_counter()
    res_a = run_part_a()
    dt_a = time.perf_counter() - ta
    print(
        f"[Part A] Tested {res_a.tested:,} configs in {dt_a:.2f}s | "
        f"best_crib={res_a.best_crib}/{TOTAL_CRIBS} (IoC={res_a.best_ioc_at_best_crib:.5f})"
    )

    tb = time.perf_counter()
    res_b = run_part_b()
    dt_b = time.perf_counter() - tb
    print(
        f"[Part B] Tested {res_b.tested:,} configs in {dt_b:.2f}s | "
        f"best_crib={res_b.best_crib}/{TOTAL_CRIBS} (IoC={res_b.best_ioc_at_best_crib:.5f})"
    )

    tc = time.perf_counter()
    res_c = run_part_c()
    dt_c = time.perf_counter() - tc
    print(
        f"[Part C] Tested {res_c.tested:,} configs in {dt_c:.2f}s | "
        f"best_crib={res_c.best_crib}/{TOTAL_CRIBS} (IoC={res_c.best_ioc_at_best_crib:.5f})"
    )

    total_tested = res_a.tested + res_b.tested + res_c.tested
    total_time = time.perf_counter() - t0

    all_top = res_a.top + res_b.top + res_c.top
    all_top.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    global_best = all_top[0] if all_top else (0, 0.0, float("-inf"), "none", "")

    print("\n" + "-" * 78)
    print("TOP CANDIDATES PER SECTION")
    print("-" * 78)
    for res in (res_a, res_b, res_c):
        print(f"\n>>> {res.section} (tested={res.tested:,}, best={res.best_crib}/{TOTAL_CRIBS})")
        for hits, ioc, ll, label, pt in res.top[:5]:
            chi2 = chi_squared_english(pt)
            print(
                f"  crib={hits:2d}/24 | IoC={ioc:.5f} | chi2={chi2:6.1f} | ll={ll:.3f} | {label}"
            )
            print(f"    PT: {pt}")

    print("\n" + "=" * 78)
    print(f"SUMMARY (elapsed {total_time:.2f}s)")
    print(f"  Total configurations tested : {total_tested:,}")
    print(f"  Global best crib match      : {global_best[0]}/{TOTAL_CRIBS}")
    print(f"  IoC of best candidate       : {global_best[1]:.5f}")
    print(f"  Best model                  : {global_best[3]}")
    print(f"  Best preview                : {global_best[4]}")
    status = "promising" if global_best[0] >= 12 or (global_best[0] >= 8 and global_best[1] >= 0.055) else "ruled_out"
    print(f"  Recommended status          : {status}")
    print("=" * 78)


if __name__ == "__main__":
    main()
