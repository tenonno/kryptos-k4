"""Milestone 2: Rigorous verification of carry-propagating arithmetic & chain-addition hand ciphers on Kryptos K4.

Models tested:
  1. Base-26 columnar arithmetic with carry (ADD, SUB_PK, SUB_KP; LTR & RTL; STD & KRY)
     - Exact crib-consistency DP for periodic keys p = 1..20
     - Exact crib-consistency + small columnar transposition (w = 2..6, all 872 perms, p = 2..10,
       both Sub-then-Trans and Trans-then-Sub)
  2. Base-26 self-accumulating / chain arithmetic (carry-propagating PT-autokey & CT-autokey)
     - Exact verification for lags L = 1..12 (STD & KRY; LTR & RTL; serial carry & lagged carry;
       ADD, SUB_PF, SUB_FP; plus constant offset k = 0..25)
  3. 2-digit decimal carry arithmetic (00..25, 01..26, Polybius 11..55)
     - 80 Kryptos/Berlin keywords: 194-digit full decimal carry, per-pair arithmetic, mod-10 chain + shift
     - Exact backtracking over periodic digit keys p = 2..12 with base-10 carry and mod-26/Polybius reduction
  4. VIC-style chain addition (Lagged Fibonacci mod 10 & carry-propagating) keystream
     - Important dates/coordinates, ~80 keyword-derived seeds, exhaustive 4-digit (0000..9999),
       and exhaustive 5-digit (00000..99999) seeds across STD/KRY x Vig/Beau/Var (1-digit & 2-digit mod 26).

All 4 models include planted synthetic positive tests asserted before running on K4,
and top K4 candidates are evaluated on non-crib 73 chars (IoC, English bigram score)
plus a 200-shuffle negative control.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import (
    CRIB_CHARS,
    CRIBS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import ENGLISH_FREQ, chi_squared_english, index_of_coincidence

OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "carry_results.json"

N = len(K4_CIPHERTEXT)  # 97
NON_CRIB_INDICES = [i for i in range(N) if i not in CRIB_CHARS]
NON_CRIB_BIGRAM_STARTS = [
    i for i in range(N - 1) if i not in CRIB_CHARS and (i + 1) not in CRIB_CHARS
]

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}

# Standard English bigram probabilities (%) for top common bigrams + monogram fallback
_TOP_BIGRAMS_PCT: dict[str, float] = {
    "TH": 3.56, "HE": 3.07, "IN": 2.43, "ER": 2.05, "AN": 1.99,
    "RE": 1.85, "ON": 1.76, "AT": 1.49, "EN": 1.45, "ND": 1.35,
    "TI": 1.34, "ES": 1.34, "OR": 1.28, "TE": 1.20, "OF": 1.17,
    "ED": 1.17, "IS": 1.13, "IT": 1.12, "AL": 1.09, "AR": 1.07,
    "ST": 1.05, "TO": 1.04, "NT": 1.04, "NG": 0.95, "SE": 0.93,
    "HA": 0.93, "AS": 0.87, "OU": 0.87, "IO": 0.83, "LE": 0.83,
    "VE": 0.83, "CO": 0.79, "ME": 0.79, "DE": 0.76, "HI": 0.76,
    "RI": 0.73, "RO": 0.73, "IC": 0.70, "NE": 0.69, "EA": 0.69,
    "RA": 0.69, "CE": 0.65, "LI": 0.62, "CH": 0.60, "LL": 0.58,
    "BE": 0.58, "MA": 0.57, "SI": 0.55, "OM": 0.55, "UR": 0.54,
    "CA": 0.53, "EL": 0.53, "TA": 0.53, "LA": 0.53, "NS": 0.51,
    "DI": 0.50, "FO": 0.49, "HO": 0.48, "PE": 0.48, "EC": 0.48,
    "PR": 0.47, "NO": 0.47, "CT": 0.46, "US": 0.45, "AC": 0.45,
    "OT": 0.44, "IL": 0.43, "TR": 0.43, "LY": 0.43, "NC": 0.42,
    "ET": 0.41, "UT": 0.41, "SS": 0.41, "SO": 0.40, "RS": 0.40,
    "UN": 0.40, "LO": 0.39, "WA": 0.39, "GE": 0.39, "IE": 0.39,
    "WH": 0.38, "EE": 0.38, "WI": 0.37, "EM": 0.37, "AD": 0.37,
    "OL": 0.37, "RT": 0.36, "PO": 0.36, "WE": 0.36, "NA": 0.35,
    "UL": 0.35, "NI": 0.34, "TS": 0.34, "MO": 0.34, "OW": 0.33,
    "PA": 0.33, "IM": 0.32, "MI": 0.32, "AI": 0.32, "SH": 0.32,
    "IR": 0.32, "SU": 0.31, "ID": 0.31, "OS": 0.30, "IV": 0.30,
    "IA": 0.29, "AM": 0.29, "FI": 0.29, "CI": 0.28, "VI": 0.27,
    "PL": 0.26, "IG": 0.26, "TU": 0.26, "EV": 0.26, "LD": 0.25,
    "RY": 0.25, "MP": 0.25, "FE": 0.24, "BL": 0.23, "AB": 0.23,
    "GH": 0.23, "TY": 0.23, "OP": 0.22, "WO": 0.22, "SA": 0.22,
    "AY": 0.22, "EX": 0.21, "KE": 0.21, "FR": 0.21, "OO": 0.21,
    "AV": 0.20, "AG": 0.20, "IF": 0.20, "AP": 0.20, "GR": 0.20,
    "OD": 0.19, "BO": 0.19, "SP": 0.19, "RD": 0.19, "DO": 0.19,
    "UC": 0.19, "BU": 0.18, "EI": 0.18, "OV": 0.18, "BY": 0.18,
    "RM": 0.18, "EP": 0.18, "TT": 0.18, "OC": 0.17, "FA": 0.17,
    "EF": 0.17, "CU": 0.17, "RN": 0.17, "SC": 0.16, "GI": 0.16,
    "DA": 0.16, "YO": 0.16, "CR": 0.16, "CL": 0.15, "DU": 0.15,
    "GA": 0.15, "QU": 0.15, "CK": 0.15, "GO": 0.14, "UP": 0.14,
}


def _build_bigram_logp() -> dict[str, float]:
    table: dict[str, float] = {}
    for a in STD_ALPHABET:
        for b in STD_ALPHABET:
            bg = a + b
            if bg in _TOP_BIGRAMS_PCT:
                p = _TOP_BIGRAMS_PCT[bg] / 100.0
            else:
                # Independent fallback scaled down so unseen/rare bigrams are penalized
                p = 0.25 * (ENGLISH_FREQ[a] / 100.0) * (ENGLISH_FREQ[b] / 100.0)
            table[bg] = math.log(max(p, 1e-6))
    return table


BIGRAM_LOGP = _build_bigram_logp()


def non_crib_metrics(candidate: str) -> dict[str, float]:
    """Compute IoC, bigram log-likelihood, and chi2 strictly on the 73 non-crib characters."""
    nc_text = "".join(candidate[i] for i in NON_CRIB_INDICES)
    ioc = index_of_coincidence(nc_text)
    chi2 = chi_squared_english(nc_text)
    bg_ll = (
        sum(BIGRAM_LOGP[candidate[i : i + 2]] for i in NON_CRIB_BIGRAM_STARTS)
        / len(NON_CRIB_BIGRAM_STARTS)
    )
    return {
        "non_crib_ioc": round(ioc, 5),
        "non_crib_bigram_ll": round(bg_ll, 4),
        "non_crib_chi2": round(chi2, 2),
    }


def shuffle_negative_control(
    candidate: str, n_shuffles: int = 200, seed: int = 20260401
) -> dict[str, Any]:
    """Compare candidate's non-crib bigram LL & IoC against 200 shuffles of its non-crib chars,
    plus 200 random uniform 73-char baselines."""
    rng = random.Random(seed)
    obs = non_crib_metrics(candidate)
    nc_chars = [candidate[i] for i in NON_CRIB_INDICES]

    # 1. Permutation control (preserves letter frequencies, destroys bigram structure)
    shuf_bgs: list[float] = []
    buf = list(candidate)
    for _ in range(n_shuffles):
        perm = nc_chars[:]
        rng.shuffle(perm)
        for idx, ch in zip(NON_CRIB_INDICES, perm):
            buf[idx] = ch
        s = "".join(buf)
        bg = (
            sum(BIGRAM_LOGP[s[i : i + 2]] for i in NON_CRIB_BIGRAM_STARTS)
            / len(NON_CRIB_BIGRAM_STARTS)
        )
        shuf_bgs.append(bg)
    p_bigram_perm = sum(1 for v in shuf_bgs if v >= obs["non_crib_bigram_ll"]) / n_shuffles

    # 2. Uniform random 73-char control (tests both IoC and bigram LL against random cipher output)
    rand_iocs: list[float] = []
    rand_bgs: list[float] = []
    for _ in range(n_shuffles):
        rchars = [rng.choice(STD_ALPHABET) for _ in range(len(NON_CRIB_INDICES))]
        for idx, ch in zip(NON_CRIB_INDICES, rchars):
            buf[idx] = ch
        s = "".join(buf)
        rand_iocs.append(index_of_coincidence("".join(rchars)))
        rand_bgs.append(
            sum(BIGRAM_LOGP[s[i : i + 2]] for i in NON_CRIB_BIGRAM_STARTS)
            / len(NON_CRIB_BIGRAM_STARTS)
        )
    p_ioc_rand = sum(1 for v in rand_iocs if v >= obs["non_crib_ioc"]) / n_shuffles
    p_bg_rand = sum(1 for v in rand_bgs if v >= obs["non_crib_bigram_ll"]) / n_shuffles

    return {
        "n_shuffles": n_shuffles,
        "observed": obs,
        "perm_bigram_mean": round(sum(shuf_bgs) / n_shuffles, 4),
        "p_bigram_vs_perm": round(p_bigram_perm, 4),
        "rand_ioc_mean": round(sum(rand_iocs) / n_shuffles, 5),
        "p_ioc_vs_rand": round(p_ioc_rand, 4),
        "rand_bigram_mean": round(sum(rand_bgs) / n_shuffles, 4),
        "p_bigram_vs_rand": round(p_bg_rand, 4),
    }


# ~80 Kryptos / Berlin / CIA / Carter / sculpture keywords
KEYWORDS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "BERLIN", "CLOCK", "WELTZEITUHR", "ALEXANDERPLATZ", "SANBORN",
    "SCHEIDT", "LANGLEY", "SHADOW", "FORCES", "LUCID",
    "MEMORY", "ILLUSION", "NUANCE", "IQLUSION", "UNDERGRUUND",
    "VIRTUALLY", "INVISIBLE", "DIGETAL", "INTERPRETATU", "DESPARATLY",
    "SLOWLY", "REMAINS", "PASSAGE", "DEBRIS", "DOORWAY",
    "TREMBLING", "BREACH", "CANDLE", "FLAME", "CHAMBER",
    "CARTER", "TUTANKHAMUN", "HOWARD", "EGYPT", "CAIRO",
    "TOMB", "PHARAOH", "COMPASS", "MAGNETIC", "LODESTONE",
    "NORTH", "EAST", "SOUTH", "WEST", "NORTHEAST",
    "NORTHWEST", "SOUTHEAST", "SOUTHWEST", "WORLD", "TIME",
    "ZONE", "HOUR", "WALL", "FALL", "NOVEMBER",
    "OCTOBER", "GERMANY", "CHECKPOINT", "CHARLIE", "BRANDENBURG",
    "ENIGMA", "CIPHER", "SECRET", "AGENCY", "CENTRAL",
    "INTELLIGENCE", "MATRIX", "VIGENERE", "BEAUFORT", "QUAGMIRE",
    "ANTIPODES", "COPPER", "GRANITE", "QUARTZ", "MORSE",
    "WEBSTER", "CIA", "SCULPTURE", "POSITION", "COORDINATES",
]

IMPORTANT_SEEDS: list[str] = [
    "19891109", "19901103", "19901003", "1989", "1990", "1969", "1986",
    "385765", "770844", "3857655", "7708440", "38576577", "77084438",
    "3857657708", "198911", "199011", "11091989", "11031990",
    "09111989", "03111990", "1989110919", "1990110319",
    "38576", "77084", "1945", "1961", "19890", "19900",
    "241989", "12345", "54321", "01234", "31415", "314159",
    "271828", "161803", "1922", "19221126", "26111922",
]


# Synthetic 97-char English plaintext with exact K4 cribs embedded
PLANTED_PT: str = (
    "BETWEEN" "SUBTLESHADINGA"  # 0..20 (len 21)
    "EASTNORTHEAST"             # 21..33 (len 13)
    "ANDTHEABSENCEOFLIGHTLIESTHENU"  # 34..62 (len 29)
    "BERLINCLOCK"               # 63..73 (len 11)
    "OFALEXANDERPLATZINBERLI"   # 74..96 (len 23)
)
assert len(PLANTED_PT) == 97
assert check_cribs(PLANTED_PT) == (24, 24)


# =============================================================================
# MODEL 1: Base-26 Columnar Arithmetic with Carry (p=1..20 + Transposition w=2..6)
# =============================================================================

def base26_carry_encrypt(
    pt: str,
    key: list[int],
    alphabet: str,
    op: str,
    direction: str,
    c0: int = 0,
) -> str:
    """Encrypt `pt` with periodic `key` in base-26 with carry/borrow propagation."""
    idx = ALPHA_IDX[alphabet]
    alpha = ALPHABETS[alphabet]
    n = len(pt)
    p = len(key)
    p_vals = [idx[ch] for ch in pt]
    c_vals = [0] * n
    order = range(n) if direction == "LTR" else range(n - 1, -1, -1)
    carry = c0
    for i in order:
        pv = p_vals[i]
        kv = key[i % p]
        if op == "ADD":
            s = pv + kv + carry
            c_vals[i] = s % 26
            carry = s // 26
        elif op == "SUB_PK":
            d = pv - kv - carry
            if d < 0:
                c_vals[i] = d + 26
                carry = 1
            else:
                c_vals[i] = d
                carry = 0
        elif op == "SUB_KP":
            d = kv - pv - carry
            if d < 0:
                c_vals[i] = d + 26
                carry = 1
            else:
                c_vals[i] = d
                carry = 0
        else:
            raise ValueError(op)
    return "".join(alpha[v] for v in c_vals)


def base26_carry_decrypt(
    ct: str,
    key: list[int],
    alphabet: str,
    op: str,
    direction: str,
    c0: int = 0,
) -> str:
    """Exact inverse of base26_carry_encrypt."""
    idx = ALPHA_IDX[alphabet]
    alpha = ALPHABETS[alphabet]
    n = len(ct)
    p = len(key)
    c_vals = [idx[ch] for ch in ct]
    p_vals = [0] * n
    order = range(n) if direction == "LTR" else range(n - 1, -1, -1)
    carry = c0
    for i in order:
        cv = c_vals[i]
        kv = key[i % p]
        if op == "ADD":
            pv = (cv - kv - carry) % 26
            carry = (pv + kv + carry) // 26
            p_vals[i] = pv
        elif op == "SUB_PK":
            s = cv + kv + carry
            p_vals[i] = s % 26
            carry = s // 26
        elif op == "SUB_KP":
            d = kv - cv - carry
            if d < 0:
                p_vals[i] = d + 26
                carry = 1
            else:
                p_vals[i] = d
                carry = 0
        else:
            raise ValueError(op)
    return "".join(alpha[v] for v in p_vals)


def _recover_block_keys_base26(
    p_vals: list[int],
    c_vals: list[int],
    indices: list[int],
    op: str,
    direction: str,
    c_in: int,
) -> list[tuple[int, int]]:
    """Given contiguous crib indices, recover (pos, key_digit) pairs for a fixed entry carry."""
    seq = indices if direction == "LTR" else list(reversed(indices))
    carry = c_in
    out: list[tuple[int, int]] = []
    for i in seq:
        pv = p_vals[i]
        cv = c_vals[i]
        if op == "ADD":
            kv = (cv - pv - carry) % 26
            carry = (pv + kv + carry) // 26
        elif op == "SUB_PK":
            kv = (pv - cv - carry) % 26
            carry = 1 if (pv - kv - carry) < 0 else 0
        elif op == "SUB_KP":
            kv = (cv + pv + carry) % 26
            carry = 1 if (kv - pv - carry) < 0 else 0
        else:
            raise ValueError(op)
        out.append((i, kv))
    return out


def solve_model1_aligned(
    ct: str,
    periods: range,
    alphabets: tuple[str, ...] = ("STD", "KRY"),
    ops: tuple[str, ...] = ("ADD", "SUB_PK", "SUB_KP"),
    dirs: tuple[str, ...] = ("LTR", "RTL"),
) -> list[dict[str, Any]]:
    """Mathematically exact crib-consistency solver for base-26 carry periodic ciphers."""
    block_a = list(range(21, 34))
    block_b = list(range(63, 74))
    hits: list[dict[str, Any]] = []

    for alpha_name in alphabets:
        idx = ALPHA_IDX[alpha_name]
        alpha = ALPHABETS[alpha_name]
        c_vals = [idx[ch] for ch in ct]
        p_vals = [idx[CRIB_CHARS[i]] if i in CRIB_CHARS else -1 for i in range(len(ct))]

        for op in ops:
            for direction in dirs:
                # Precompute the 2 key sequences for Block A and 2 for Block B
                rec_a = [
                    _recover_block_keys_base26(p_vals, c_vals, block_a, op, direction, ca)
                    for ca in (0, 1)
                ]
                rec_b = [
                    _recover_block_keys_base26(p_vals, c_vals, block_b, op, direction, cb)
                    for cb in (0, 1)
                ]
                for ca in (0, 1):
                    for cb in (0, 1):
                        pairs = rec_a[ca] + rec_b[cb]
                        for p in periods:
                            key_map: dict[int, int] = {}
                            ok = True
                            for pos, kv in pairs:
                                r = pos % p
                                if r in key_map:
                                    if key_map[r] != kv:
                                        ok = False
                                        break
                                else:
                                    key_map[r] = kv
                            if not ok:
                                continue
                            # Consistent on all 24 cribs!
                            fully_determined = len(key_map) == p
                            if fully_determined:
                                key_list = [key_map[r] for r in range(p)]
                                key_str = "".join(alpha[v] for v in key_list)
                                # Verify full 97-char decryption carry continuity for c0 in {0, 1}
                                for c0 in (0, 1):
                                    pt = base26_carry_decrypt(ct, key_list, alpha_name, op, direction, c0=c0)
                                    matched, total = check_cribs(pt)
                                    if matched == total:
                                        hits.append({
                                            "alpha": alpha_name,
                                            "op": op,
                                            "dir": direction,
                                            "period": p,
                                            "c_entry": [ca, cb],
                                            "c0": c0,
                                            "fully_determined": True,
                                            "key": key_str,
                                            "plaintext": pt,
                                            "crib_matches": matched,
                                            "metrics": non_crib_metrics(pt),
                                        })
                            else:
                                # Partially determined (can only happen for p >= 14)
                                key_pattern = "".join(
                                    alpha[key_map[r]] if r in key_map else "?" for r in range(p)
                                )
                                hits.append({
                                    "alpha": alpha_name,
                                    "op": op,
                                    "dir": direction,
                                    "period": p,
                                    "c_entry": [ca, cb],
                                    "fully_determined": False,
                                    "determined_positions": len(key_map),
                                    "key_pattern": key_pattern,
                                    "crib_matches": 24,
                                })
    return hits


def columnar_encrypt(text: str, perm: tuple[int, ...]) -> str:
    """Standard columnar transposition: write row-by-row of width w, read columns in `perm` order."""
    w = len(perm)
    n = len(text)
    cols = [text[c::w] for c in range(w)]
    return "".join(cols[c] for c in perm)


def columnar_decrypt(ct: str, perm: tuple[int, ...]) -> str:
    """Inverse of columnar_encrypt."""
    w = len(perm)
    n = len(ct)
    base_len, rem = divmod(n, w)
    col_lens = [base_len + (1 if c < rem else 0) for c in range(w)]
    cols = [""] * w
    pos = 0
    for c in perm:
        cl = col_lens[c]
        cols[c] = ct[pos : pos + cl]
        pos += cl
    out: list[str] = []
    for r in range(base_len + (1 if rem > 0 else 0)):
        for c in range(w):
            if r < len(cols[c]):
                out.append(cols[c][r])
    return "".join(out)


def columnar_index_map(n: int, perm: tuple[int, ...]) -> list[int]:
    """Return `out_pos` such that `columnar_encrypt(text, perm)[out_pos[i]] == text[i]`."""
    w = len(perm)
    base_len, rem = divmod(n, w)
    col_lens = [base_len + (1 if c < rem else 0) for c in range(w)]
    col_starts = [0] * w
    pos = 0
    for c in perm:
        col_starts[c] = pos
        pos += col_lens[c]
    out_pos = [0] * n
    for i in range(n):
        r, c = divmod(i, w)
        out_pos[i] = col_starts[c] + r
    return out_pos


def solve_model1_trans_then_sub_single(
    ct: str,
    perm: tuple[int, ...],
    periods: range,
    alphabets: tuple[str, ...] = ("STD", "KRY"),
    ops: tuple[str, ...] = ("ADD", "SUB_PK", "SUB_KP"),
    dirs: tuple[str, ...] = ("LTR", "RTL"),
) -> list[dict[str, Any]]:
    """Exact solver for Order B: P -> columnar_encrypt(perm) -> base26_carry_encrypt -> C."""
    n = len(ct)
    out_pos = columnar_index_map(n, perm)
    # Map crib positions into intermediate transposed text T
    t_cribs: dict[int, str] = {out_pos[i]: ch for i, ch in CRIB_CHARS.items()}
    known_positions = sorted(t_cribs.keys())

    # Group known_positions into contiguous runs in T
    runs: list[list[int]] = []
    cur: list[int] = [known_positions[0]]
    for pos in known_positions[1:]:
        if pos == cur[-1] + 1:
            cur.append(pos)
        else:
            runs.append(cur)
            cur = [pos]
    runs.append(cur)

    hits: list[dict[str, Any]] = []
    for alpha_name in alphabets:
        idx = ALPHA_IDX[alpha_name]
        alpha = ALPHABETS[alpha_name]
        c_vals = [idx[ch] for ch in ct]
        t_vals = [idx[t_cribs[i]] if i in t_cribs else -1 for i in range(n)]

        for op in ops:
            for direction in dirs:
                # For each run, precompute the 2 possible key-digit lists (c_in = 0 or 1)
                run_opts: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = []
                for run in runs:
                    opt0 = _recover_block_keys_base26(t_vals, c_vals, run, op, direction, 0)
                    opt1 = _recover_block_keys_base26(t_vals, c_vals, run, op, direction, 1)
                    run_opts.append((opt0, opt1))

                for p in periods:
                    # Fast necessary filter: for each residue r, intersect {k(0), k(1)} across all positions
                    allowed: list[int] = [(1 << 26) - 1] * p
                    possible = True
                    for opt0, opt1 in run_opts:
                        for (pos, k0), (_, k1) in zip(opt0, opt1):
                            r = pos % p
                            allowed[r] &= (1 << k0) | (1 << k1)
                            if allowed[r] == 0:
                                possible = False
                                break
                        if not possible:
                            break
                    if not possible:
                        continue

                    # Exact backtracking over runs' entry carries
                    assigned = [-1] * p
                    solutions: list[list[int]] = []

                    def backtrack(ri: int) -> None:
                        if ri == len(run_opts):
                            solutions.append(assigned[:])
                            return
                        for opt in run_opts[ri]:
                            changed: list[int] = []
                            ok = True
                            for pos, kv in opt:
                                r = pos % p
                                if assigned[r] == -1:
                                    assigned[r] = kv
                                    changed.append(r)
                                elif assigned[r] != kv:
                                    ok = False
                                    break
                            if ok:
                                backtrack(ri + 1)
                            for r in changed:
                                assigned[r] = -1

                    backtrack(0)
                    for sol in solutions:
                        if -1 not in sol:
                            for c0 in (0, 1):
                                t_dec = base26_carry_decrypt(ct, sol, alpha_name, op, direction, c0=c0)
                                pt = columnar_decrypt(t_dec, perm)
                                matched, total = check_cribs(pt)
                                if matched == total:
                                    hits.append({
                                        "order": "Trans-then-Sub",
                                        "width": len(perm),
                                        "perm": list(perm),
                                        "alpha": alpha_name,
                                        "op": op,
                                        "dir": direction,
                                        "period": p,
                                        "c0": c0,
                                        "key": "".join(alpha[v] for v in sol),
                                        "plaintext": pt,
                                        "crib_matches": matched,
                                        "metrics": non_crib_metrics(pt),
                                    })
    return hits


def run_model1(ct: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1A: Pure periodic p=1..20
    pure_hits = solve_model1_aligned(ct, range(1, 21))

    # 1B: Small columnar transposition w=2..6 (all 872 perms), p=2..10
    trans_hits: list[dict[str, Any]] = []
    total_perms = 0
    for w in range(2, 7):
        for perm in itertools.permutations(range(w)):
            total_perms += 1
            # Order A: Sub-then-Trans (invert transposition on CT first)
            m = columnar_decrypt(ct, perm)
            sub_hits = solve_model1_aligned(m, range(2, 11))
            for h in sub_hits:
                h["order"] = "Sub-then-Trans"
                h["width"] = w
                h["perm"] = list(perm)
                trans_hits.append(h)

            # Order B: Trans-then-Sub
            ts_hits = solve_model1_trans_then_sub_single(ct, perm, range(2, 11))
            trans_hits.extend(ts_hits)

    elapsed = time.perf_counter() - t0
    return {
        "model": "Model 1: Base-26 Carry Arithmetic (Periodic + Small Columnar Transposition)",
        "pure_periods_tested": "1..20",
        "pure_configs_tested": 20 * 2 * 3 * 2,
        "pure_hits_count": len(pure_hits),
        "pure_hits": pure_hits[:20],
        "trans_widths_tested": "2..6",
        "trans_perms_tested": total_perms,
        "trans_periods_tested": "2..10",
        "trans_configs_tested": total_perms * 2 * 9 * 2 * 3 * 2,
        "trans_hits_count": len(trans_hits),
        "trans_hits": trans_hits[:20],
        "elapsed_sec": round(elapsed, 3),
    }


# =============================================================================
# MODEL 2: Base-26 Self-Accumulating / Chain Arithmetic (Carry Autokey, lag=1..12)
# =============================================================================

def autokey_carry_encrypt(
    pt: str,
    primer: list[int],
    alphabet: str,
    feedback: str,      # "PT" or "CT"
    op: str,            # "ADD", "SUB_PF", "SUB_FP"
    direction: str,     # "LTR" or "RTL"
    carry_mode: str,    # "serial" (t-1) or "lagged" (t-L)
    k_offset: int = 0,
    c0: int = 0,
) -> str:
    """Encrypt with base-26 carry-propagating autokey of lag L = len(primer)."""
    idx = ALPHA_IDX[alphabet]
    alpha = ALPHABETS[alphabet]
    n = len(pt)
    L = len(primer)
    p_seq = [idx[ch] for ch in (pt if direction == "LTR" else pt[::-1])]
    c_seq = [0] * n
    carries = [c0] * L
    serial_c = c0

    for t in range(n):
        pv = p_seq[t]
        if t < L:
            fv = primer[t]
        else:
            fv = p_seq[t - L] if feedback == "PT" else c_seq[t - L]
        cin = serial_c if carry_mode == "serial" else carries[t % L]

        if op == "ADD":
            s = pv + fv + k_offset + cin
            cv = s % 26
            cout = s // 26
        elif op == "SUB_PF":
            d = pv - fv - k_offset - cin
            if d < 0:
                cv = d % 26
                cout = (-d + 25) // 26
            else:
                cv = d % 26
                cout = 0
        elif op == "SUB_FP":
            d = fv - pv - k_offset - cin
            if d < 0:
                cv = d % 26
                cout = (-d + 25) // 26
            else:
                cv = d % 26
                cout = 0
        else:
            raise ValueError(op)
        c_seq[t] = cv
        if carry_mode == "serial":
            serial_c = cout
        else:
            carries[t % L] = cout

    out = "".join(alpha[v] for v in c_seq)
    return out if direction == "LTR" else out[::-1]


def _step_autokey_forward(pv: int, fv: int, op: str, k_offset: int, cin: int) -> tuple[int, int]:
    if op == "ADD":
        s = pv + fv + k_offset + cin
        return s % 26, s // 26
    elif op == "SUB_PF":
        d = pv - fv - k_offset - cin
        if d < 0:
            return d % 26, (-d + 25) // 26
        return d % 26, 0
    elif op == "SUB_FP":
        d = fv - pv - k_offset - cin
        if d < 0:
            return d % 26, (-d + 25) // 26
        return d % 26, 0
    raise ValueError(op)


def _step_autokey_invert_p(cv: int, fv: int, op: str, k_offset: int, cin: int) -> tuple[int, int]:
    """Given cv, fv, op, k_offset, cin, uniquely recover (pv, cout)."""
    if op == "ADD":
        pv = (cv - fv - k_offset - cin) % 26
        _, cout = _step_autokey_forward(pv, fv, op, k_offset, cin)
        return pv, cout
    elif op == "SUB_PF":
        pv = (cv + fv + k_offset + cin) % 26
        _, cout = _step_autokey_forward(pv, fv, op, k_offset, cin)
        return pv, cout
    elif op == "SUB_FP":
        pv = (fv - cv - k_offset - cin) % 26
        _, cout = _step_autokey_forward(pv, fv, op, k_offset, cin)
        return pv, cout
    raise ValueError(op)


def solve_model2(
    ct: str,
    lags: range = range(1, 13),
    k_offsets: range = range(0, 26),
) -> dict[str, Any]:
    """Exact exhaustive solver for Model 2 (CT-autokey & PT-autokey, serial & lagged carry)."""
    t0 = time.perf_counter()
    n = len(ct)
    hits: list[dict[str, Any]] = []
    configs_checked = 0

    for alpha_name in ("STD", "KRY"):
        idx = ALPHA_IDX[alpha_name]
        alpha = ALPHABETS[alpha_name]

        for direction in ("LTR", "RTL"):
            if direction == "LTR":
                c_seq = [idx[ch] for ch in ct]
                p_known = {i: idx[ch] for i, ch in CRIB_CHARS.items()}
                # Block A is 21..33, Block B is 63..73
                blk1 = list(range(21, 34))
                blk2 = list(range(63, 74))
            else:
                c_seq = [idx[ch] for ch in ct[::-1]]
                p_known = {n - 1 - i: idx[ch] for i, ch in CRIB_CHARS.items()}
                # In reversed coords: Block B (63..73) -> 23..33, Block A (21..33) -> 63..75
                blk1 = list(range(23, 34))  # len 11
                blk2 = list(range(63, 76))  # len 13

            for feedback in ("CT", "PT"):
                for op in ("ADD", "SUB_PF", "SUB_FP"):
                    for carry_mode in ("serial", "lagged"):
                        for L in lags:
                            for k_off in k_offsets:
                                configs_checked += 1
                                # Max carry value when k_off > 0 can be 0, 1, or 2 (25+25+25+2=77 -> //26 = 2)
                                max_c = 1 if k_off == 0 else 2
                                carry_range = range(max_c + 1)

                                if feedback == "CT":
                                    # In both blk1 and blk2, P_t, C_t, and C_{t-L} are ALL known!
                                    if carry_mode == "serial":
                                        ok1 = False
                                        for c_in in carry_range:
                                            c = c_in
                                            good = True
                                            for t in blk1:
                                                cv_pred, c = _step_autokey_forward(
                                                    p_known[t], c_seq[t - L], op, k_off, c
                                                )
                                                if cv_pred != c_seq[t]:
                                                    good = False
                                                    break
                                            if good:
                                                ok1 = True
                                                break
                                        if not ok1:
                                            continue
                                        ok2 = False
                                        for c_in in carry_range:
                                            c = c_in
                                            good = True
                                            for t in blk2:
                                                cv_pred, c = _step_autokey_forward(
                                                    p_known[t], c_seq[t - L], op, k_off, c
                                                )
                                                if cv_pred != c_seq[t]:
                                                    good = False
                                                    break
                                            if good:
                                                ok2 = True
                                                break
                                        if ok2:
                                            # Reconstruct full plaintext from blk1 start forward (and check blk2!)
                                            for c_in in carry_range:
                                                c = c_in
                                                good = True
                                                for t in blk1:
                                                    cv_pred, c = _step_autokey_forward(
                                                        p_known[t], c_seq[t - L], op, k_off, c
                                                    )
                                                    if cv_pred != c_seq[t]:
                                                        good = False
                                                        break
                                                if not good:
                                                    continue
                                                # Propagate from blk1[-1]+1 to n-1
                                                p_rec = dict(p_known)
                                                c_cur = c
                                                for t in range(blk1[-1] + 1, n):
                                                    pv, c_cur = _step_autokey_invert_p(
                                                        c_seq[t], c_seq[t - L], op, k_off, c_cur
                                                    )
                                                    p_rec[t] = pv
                                                # Check blk2 exact match with propagated carry!
                                                if all(p_rec[t] == p_known[t] for t in blk2):
                                                    hits.append({
                                                        "alpha": alpha_name,
                                                        "dir": direction,
                                                        "feedback": feedback,
                                                        "op": op,
                                                        "carry_mode": carry_mode,
                                                        "lag": L,
                                                        "k_offset": k_off,
                                                        "c_entry_blk1": c_in,
                                                        "crib_matches": 24,
                                                    })
                                    else:
                                        # Lagged carry: each lane t % L is independent!
                                        all_lanes_ok = True
                                        for lane in range(L):
                                            lane_ok = False
                                            for c_in in carry_range:
                                                c = c_in
                                                good = True
                                                for t in blk1:
                                                    if t % L != lane:
                                                        continue
                                                    cv_pred, c = _step_autokey_forward(
                                                        p_known[t], c_seq[t - L], op, k_off, c
                                                    )
                                                    if cv_pred != c_seq[t]:
                                                        good = False
                                                        break
                                                if not good:
                                                    continue
                                                # Propagate this lane from blk1 to blk2!
                                                t_start = max((t for t in blk1 if t % L == lane), default=-1)
                                                if t_start != -1:
                                                    c_cur = c
                                                    for t in range(t_start + L, n, L):
                                                        pv, c_cur = _step_autokey_invert_p(
                                                            c_seq[t], c_seq[t - L], op, k_off, c_cur
                                                        )
                                                        if t in p_known and pv != p_known[t]:
                                                            good = False
                                                            break
                                                if good:
                                                    lane_ok = True
                                                    break
                                            if not lane_ok:
                                                all_lanes_ok = False
                                                break
                                        if all_lanes_ok:
                                            hits.append({
                                                "alpha": alpha_name,
                                                "dir": direction,
                                                "feedback": feedback,
                                                "op": op,
                                                "carry_mode": carry_mode,
                                                "lag": L,
                                                "k_offset": k_off,
                                                "crib_matches": 24,
                                            })
                                else:
                                    # feedback == "PT"
                                    # Inside blk1, for t >= blk1[0] + L, both P_t and P_{t-L} are known.
                                    if carry_mode == "serial":
                                        # If L <= len(blk1), we can propagate from blk1 all the way to blk2!
                                        if L <= len(blk1):
                                            t_check_start = blk1[0] + L
                                            for c_in in carry_range:
                                                c = c_in
                                                good = True
                                                for t in range(t_check_start, blk1[-1] + 1):
                                                    cv_pred, c = _step_autokey_forward(
                                                        p_known[t], p_known[t - L], op, k_off, c
                                                    )
                                                    if cv_pred != c_seq[t]:
                                                        good = False
                                                        break
                                                if not good:
                                                    continue
                                                # Now propagate deterministically from blk1[-1]+1 to blk2[-1]!
                                                p_rec = dict(p_known)
                                                c_cur = c
                                                for t in range(blk1[-1] + 1, blk2[-1] + 1):
                                                    pv, c_cur = _step_autokey_invert_p(
                                                        c_seq[t], p_rec[t - L], op, k_off, c_cur
                                                    )
                                                    p_rec[t] = pv
                                                    if t in p_known and pv != p_known[t]:
                                                        good = False
                                                        break
                                                if good:
                                                    hits.append({
                                                        "alpha": alpha_name,
                                                        "dir": direction,
                                                        "feedback": feedback,
                                                        "op": op,
                                                        "carry_mode": carry_mode,
                                                        "lag": L,
                                                        "k_offset": k_off,
                                                        "c_entry": c_in,
                                                        "crib_matches": 24,
                                                    })
                                        else:
                                            # Only happens for RTL & L == 12 (len(blk1) == 11, len(blk2) == 13):
                                            # Check blk2 internal pair (t = blk2[0] + 12 = blk2[-1]) first,
                                            # and brute-force the 1 unknown P at blk1[0]-1 (only 26 values!) to propagate blk1->blk2.
                                            # Wait: blk1[-1]+1 - 12 = blk1[0] - 1 (just 1 unknown char!).
                                            t_b2 = blk2[0] + L
                                            b2_possible = any(
                                                _step_autokey_forward(p_known[t_b2], p_known[t_b2 - L], op, k_off, c_in)[0]
                                                == c_seq[t_b2]
                                                for c_in in carry_range
                                            )
                                            if not b2_possible:
                                                continue
                                            # Exact check over 26 values of p_missing = P[blk1[0]-1] and c_in
                                            for c_in in carry_range:
                                                for p_missing in range(26):
                                                    p_rec = dict(p_known)
                                                    p_rec[blk1[0] - 1] = p_missing
                                                    c_cur = c_in
                                                    good = True
                                                    for t in range(blk1[-1] + 1, blk2[-1] + 1):
                                                        pv, c_cur = _step_autokey_invert_p(
                                                            c_seq[t], p_rec[t - L], op, k_off, c_cur
                                                        )
                                                        p_rec[t] = pv
                                                        if t in p_known and pv != p_known[t]:
                                                            good = False
                                                            break
                                                    if good:
                                                        hits.append({
                                                            "alpha": alpha_name,
                                                            "dir": direction,
                                                            "feedback": feedback,
                                                            "op": op,
                                                            "carry_mode": carry_mode,
                                                            "lag": L,
                                                            "k_offset": k_off,
                                                            "c_entry": c_in,
                                                            "p_missing": alpha[p_missing],
                                                            "crib_matches": 24,
                                                        })
                                    else:
                                        # PT-autokey with lagged carry: each lane t % L is independent!
                                        all_lanes_ok = True
                                        for lane in range(L):
                                            lane_blk1 = [t for t in blk1 if t % L == lane]
                                            lane_blk2 = [t for t in blk2 if t % L == lane]
                                            if not lane_blk1:
                                                # Only possible for RTL & L==12 (1 lane has no char in blk1)
                                                # Still check internal pairs in blk2 if >= 2 chars
                                                if len(lane_blk2) >= 2:
                                                    lane_ok = False
                                                    for c_in in carry_range:
                                                        c = c_in
                                                        good = True
                                                        for idx_t in range(1, len(lane_blk2)):
                                                            t = lane_blk2[idx_t]
                                                            cv_pred, c = _step_autokey_forward(
                                                                p_known[t], p_known[t - L], op, k_off, c
                                                            )
                                                            if cv_pred != c_seq[t]:
                                                                good = False
                                                                break
                                                        if good:
                                                            lane_ok = True
                                                            break
                                                    if not lane_ok:
                                                        all_lanes_ok = False
                                                        break
                                                continue
                                            # Lane has >= 1 char in blk1: check internal pairs + propagate to blk2!
                                            lane_ok = False
                                            for c_in in carry_range:
                                                c = c_in
                                                good = True
                                                for idx_t in range(1, len(lane_blk1)):
                                                    t = lane_blk1[idx_t]
                                                    cv_pred, c = _step_autokey_forward(
                                                        p_known[t], p_known[t - L], op, k_off, c
                                                    )
                                                    if cv_pred != c_seq[t]:
                                                        good = False
                                                        break
                                                if not good:
                                                    continue
                                                # Propagate this lane from lane_blk1[-1] + L to blk2[-1]
                                                prev_p = p_known[lane_blk1[-1]]
                                                c_cur = c
                                                for t in range(lane_blk1[-1] + L, blk2[-1] + 1, L):
                                                    pv, c_cur = _step_autokey_invert_p(
                                                        c_seq[t], prev_p, op, k_off, c_cur
                                                    )
                                                    if t in p_known and pv != p_known[t]:
                                                        good = False
                                                        break
                                                    prev_p = pv
                                                if good:
                                                    lane_ok = True
                                                    break
                                            if not lane_ok:
                                                all_lanes_ok = False
                                                break
                                        if all_lanes_ok:
                                            hits.append({
                                                "alpha": alpha_name,
                                                "dir": direction,
                                                "feedback": feedback,
                                                "op": op,
                                                "carry_mode": carry_mode,
                                                "lag": L,
                                                "k_offset": k_off,
                                                "crib_matches": 24,
                                            })

    elapsed = time.perf_counter() - t0
    return {
        "model": "Model 2: Base-26 Self-Accumulating / Carry-Propagating Autokey",
        "lags_tested": f"{lags.start}..{lags.stop - 1}",
        "k_offsets_tested": f"{k_offsets.start}..{k_offsets.stop - 1}",
        "configs_tested": configs_checked,
        "hits_count": len(hits),
        "hits": hits[:20],
        "elapsed_sec": round(elapsed, 3),
    }


# =============================================================================
# MODEL 3: 2-Digit Decimal Carry Arithmetic (00..25 / 01..26 / Polybius 11..55)
# =============================================================================

def _make_polybius_tables(alpha_name: str) -> tuple[dict[str, tuple[int, int]], list[str]]:
    """5x5 Polybius square with I/J merged, coordinates 1..5."""
    alpha25 = ALPHABETS[alpha_name].replace("J", "")
    assert len(alpha25) == 25
    enc: dict[str, tuple[int, int]] = {}
    for pos, ch in enumerate(alpha25):
        r, c = divmod(pos, 5)
        enc[ch] = (r + 1, c + 1)
    enc["J"] = enc["I"]
    return enc, list(alpha25)


POLYBIUS_DATA = {
    name: _make_polybius_tables(name) for name in ("STD", "KRY")
}


def encode_2digit(text: str, scheme: str, alpha_name: str) -> list[int]:
    """Encode letters to 2-digit decimal integers (0..99) list of length len(text)."""
    idx = ALPHA_IDX[alpha_name]
    if scheme == "00_25":
        return [idx[ch] for ch in text]
    elif scheme == "01_26":
        return [idx[ch] + 1 for ch in text]
    elif scheme == "POLY11_55":
        enc, _ = POLYBIUS_DATA[alpha_name]
        return [enc[ch][0] * 10 + enc[ch][1] for ch in text]
    raise ValueError(scheme)


def decode_2digit_val(val: int, scheme: str, alpha_name: str) -> str:
    """Map a 2-digit integer (0..99) back to a letter."""
    alpha = ALPHABETS[alpha_name]
    if scheme == "00_25":
        return alpha[val % 26]
    elif scheme == "01_26":
        return alpha[(val - 1) % 26]
    elif scheme == "POLY11_55":
        _, grid = POLYBIUS_DATA[alpha_name]
        d1, d2 = divmod(val % 100, 10)
        r = (d1 - 1) % 5
        c = (d2 - 1) % 5
        return grid[r * 5 + c]
    raise ValueError(scheme)


def _valid_2digit_preimages(ch: str, scheme: str, alpha_name: str) -> list[int]:
    """All 2-digit values v in 0..99 such that decode_2digit_val(v) == ch (with I==J for Polybius)."""
    if scheme == "POLY11_55":
        target = "I" if ch == "J" else ch
        return [v for v in range(100) if decode_2digit_val(v, scheme, alpha_name) == target]
    return [v for v in range(100) if decode_2digit_val(v, scheme, alpha_name) == ch]


def decimal_194_arith(
    a_digits: list[int],
    b_digits: list[int],
    op: str,          # "ADD", "SUB_AB", "SUB_BA"
    direction: str,   # "LTR" or "RTL"
    with_carry: bool = True,
    c0: int = 0,
) -> list[int]:
    """Digit-by-digit base-10 arithmetic on equal-length digit arrays."""
    m = len(a_digits)
    out = [0] * m
    order = range(m) if direction == "LTR" else range(m - 1, -1, -1)
    carry = c0
    for i in order:
        av = a_digits[i]
        bv = b_digits[i]
        if op == "ADD":
            s = av + bv + (carry if with_carry else 0)
            out[i] = s % 10
            carry = s // 10 if with_carry else 0
        elif op == "SUB_AB":
            d = av - bv - (carry if with_carry else 0)
            if d < 0:
                out[i] = d + 10
                carry = 1 if with_carry else 0
            else:
                out[i] = d
                carry = 0
        elif op == "SUB_BA":
            d = bv - av - (carry if with_carry else 0)
            if d < 0:
                out[i] = d + 10
                carry = 1 if with_carry else 0
            else:
                out[i] = d
                carry = 0
        else:
            raise ValueError(op)
    return out


def pairs_to_digits(pairs: list[int]) -> list[int]:
    out: list[int] = []
    for v in pairs:
        out.append(v // 10)
        out.append(v % 10)
    return out


def digits_to_pairs(digits: list[int], shift: int = 0) -> list[int]:
    m = len(digits)
    if shift:
        digits = digits[shift:] + digits[:shift]
    return [digits[2 * i] * 10 + digits[2 * i + 1] for i in range(m // 2)]


def model3_keyword_encrypt(
    pt: str,
    keyword: str,
    scheme: str,
    alpha_name: str,
    op: str,
    direction: str,
    mode: str,   # "full194_carry", "full194_mod10", "per_pair_carry"
    shift: int = 0,
    c0: int = 0,
) -> str:
    """Encrypt `pt` using Model 3 decimal 2-digit arithmetic with `keyword`."""
    p_pairs = encode_2digit(pt, scheme, alpha_name)
    k_rep = (keyword * (len(pt) // len(keyword) + 1))[: len(pt)]
    k_pairs = encode_2digit(k_rep, scheme, alpha_name)

    if mode == "per_pair_carry":
        res_pairs: list[int] = []
        for pv, kv in zip(p_pairs, k_pairs):
            if op == "ADD":
                res_pairs.append((pv + kv) % 100)
            elif op == "SUB_AB":
                res_pairs.append((pv - kv) % 100)
            elif op == "SUB_BA":
                res_pairs.append((kv - pv) % 100)
        if shift:
            res_pairs = digits_to_pairs(pairs_to_digits(res_pairs), shift=shift)
    else:
        p_dig = pairs_to_digits(p_pairs)
        k_dig = pairs_to_digits(k_pairs)
        res_dig = decimal_194_arith(
            p_dig, k_dig, op, direction, with_carry=(mode == "full194_carry"), c0=c0
        )
        res_pairs = digits_to_pairs(res_dig, shift=shift)

    return "".join(decode_2digit_val(v, scheme, alpha_name) for v in res_pairs)


def _crib_match_poly_aware(a: str, b: str, is_poly: bool) -> bool:
    if is_poly:
        return ("I" if a == "J" else a) == ("I" if b == "J" else b)
    return a == b


def solve_model3_keywords(ct: str) -> dict[str, Any]:
    """Test ~80 keywords across all Model 3 decimal 2-digit arithmetic variants (forward & inverse)."""
    block_a = (21, 34, "EASTNORTHEAST")
    block_b = (63, 74, "BERLINCLOCK")
    hits: list[dict[str, Any]] = []
    best_match = 0
    best_info: dict[str, Any] | None = None
    configs = 0

    for scheme in ("00_25", "01_26", "POLY11_55"):
        is_poly = scheme == "POLY11_55"
        for alpha_name in ("STD", "KRY"):
            c_pairs_full = encode_2digit(ct, scheme, alpha_name)
            c_dig_full = pairs_to_digits(c_pairs_full)
            pa_pairs = encode_2digit(block_a[2], scheme, alpha_name)
            pb_pairs = encode_2digit(block_b[2], scheme, alpha_name)
            pa_dig = pairs_to_digits(pa_pairs)
            pb_dig = pairs_to_digits(pb_pairs)
            ct_a = ct[21:34]
            ct_b = ct[63:74]

            for kw in KEYWORDS:
                k_rep = (kw * (N // len(kw) + 1))[:N]
                k_pairs_full = encode_2digit(k_rep, scheme, alpha_name)
                k_dig_full = pairs_to_digits(k_pairs_full)
                ka_dig = k_dig_full[42:68]
                kb_dig = k_dig_full[126:148]
                ka_pairs = k_pairs_full[21:34]
                kb_pairs = k_pairs_full[63:74]

                for op in ("ADD", "SUB_AB", "SUB_BA"):
                    # 1) Full 194-digit carry & mod10 (LTR / RTL, shift 0 / 1)
                    for mode in ("full194_carry", "full194_mod10"):
                        with_carry = mode == "full194_carry"
                        dirs = ("LTR", "RTL") if with_carry else ("LTR",)
                        for direction in dirs:
                            # (a) Forward-encrypt check on crib blocks (c_in in {0, 1})
                            c_opts = (0, 1) if with_carry else (0,)
                            for shift in (0, 1):
                                configs += 1
                                # Forward check (only shift==0 is block-local without boundary digit,
                                # for shift==1 we check interior 12+10=22 chars!)
                                best_a = 0
                                for ca in c_opts:
                                    ra = decimal_194_arith(pa_dig, ka_dig, op, direction, with_carry, ca)
                                    if shift == 0:
                                        rp = [ra[2 * i] * 10 + ra[2 * i + 1] for i in range(13)]
                                        m = sum(
                                            1 for i, v in enumerate(rp)
                                            if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_a[i], is_poly)
                                        )
                                    else:
                                        # shifted pairs inside block A: indices 1..24 -> 12 pairs corresponding to ct[21..32] or ct[22..33]
                                        rp = [ra[2 * i + 1] * 10 + ra[2 * i + 2] for i in range(12)]
                                        m1 = sum(
                                            1 for i, v in enumerate(rp)
                                            if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_a[i], is_poly)
                                        )
                                        m2 = sum(
                                            1 for i, v in enumerate(rp)
                                            if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_a[i + 1], is_poly)
                                        )
                                        m = max(m1, m2)
                                    if m > best_a:
                                        best_a = m
                                best_b = 0
                                for cb in c_opts:
                                    rb = decimal_194_arith(pb_dig, kb_dig, op, direction, with_carry, cb)
                                    if shift == 0:
                                        rp = [rb[2 * i] * 10 + rb[2 * i + 1] for i in range(11)]
                                        m = sum(
                                            1 for i, v in enumerate(rp)
                                            if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_b[i], is_poly)
                                        )
                                    else:
                                        rp = [rb[2 * i + 1] * 10 + rb[2 * i + 2] for i in range(10)]
                                        m1 = sum(
                                            1 for i, v in enumerate(rp)
                                            if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_b[i], is_poly)
                                        )
                                        m2 = sum(
                                            1 for i, v in enumerate(rp)
                                            if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_b[i + 1], is_poly)
                                        )
                                        m = max(m1, m2)
                                    if m > best_b:
                                        best_b = m
                                tot = best_a + best_b
                                target_max = 24 if shift == 0 else 22
                                if tot > best_match:
                                    best_match = tot
                                    best_info = {
                                        "kind": "forward_encrypt",
                                        "scheme": scheme, "alpha": alpha_name,
                                        "keyword": kw, "op": op, "mode": mode,
                                        "dir": direction, "shift": shift,
                                        "matches": tot, "max_possible": target_max,
                                    }
                                if tot == target_max:
                                    hits.append({
                                        "kind": "forward_encrypt",
                                        "scheme": scheme, "alpha": alpha_name,
                                        "keyword": kw, "op": op, "mode": mode,
                                        "dir": direction, "shift": shift,
                                        "matches": tot, "max_possible": target_max,
                                    })

                                # (b) Direct-decrypt check: apply arithmetic on C_dig and K_dig -> PT
                                configs += 1
                                dec_dig = decimal_194_arith(c_dig_full, k_dig_full, op, direction, with_carry, 0)
                                dec_pairs = digits_to_pairs(dec_dig, shift=shift)
                                cand = "".join(decode_2digit_val(v, scheme, alpha_name) for v in dec_pairs)
                                m_dec = sum(
                                    1 for idx_c, ch_c in CRIB_CHARS.items()
                                    if _crib_match_poly_aware(cand[idx_c], ch_c, is_poly)
                                )
                                if m_dec > best_match:
                                    best_match = m_dec
                                    best_info = {
                                        "kind": "direct_decrypt",
                                        "scheme": scheme, "alpha": alpha_name,
                                        "keyword": kw, "op": op, "mode": mode,
                                        "dir": direction, "shift": shift,
                                        "matches": m_dec, "max_possible": 24,
                                        "plaintext": cand,
                                    }
                                if m_dec >= 18:
                                    hits.append({
                                        "kind": "direct_decrypt",
                                        "scheme": scheme, "alpha": alpha_name,
                                        "keyword": kw, "op": op, "mode": mode,
                                        "dir": direction, "shift": shift,
                                        "matches": m_dec,
                                        "plaintext": cand,
                                        "metrics": non_crib_metrics(cand),
                                    })

                    # 2) Per-pair 2-digit arithmetic (mod 100 then map26)
                    configs += 1
                    ma = 0
                    for i in range(13):
                        v = (pa_pairs[i] + ka_pairs[i]) % 100 if op == "ADD" else (
                            (pa_pairs[i] - ka_pairs[i]) % 100 if op == "SUB_AB" else (ka_pairs[i] - pa_pairs[i]) % 100
                        )
                        if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_a[i], is_poly):
                            ma += 1
                    mb = 0
                    for i in range(11):
                        v = (pb_pairs[i] + kb_pairs[i]) % 100 if op == "ADD" else (
                            (pb_pairs[i] - kb_pairs[i]) % 100 if op == "SUB_AB" else (kb_pairs[i] - pb_pairs[i]) % 100
                        )
                        if _crib_match_poly_aware(decode_2digit_val(v, scheme, alpha_name), ct_b[i], is_poly):
                            mb += 1
                    if ma + mb > best_match:
                        best_match = ma + mb
                        best_info = {
                            "kind": "per_pair_forward",
                            "scheme": scheme, "alpha": alpha_name,
                            "keyword": kw, "op": op, "matches": ma + mb, "max_possible": 24,
                        }
                    if ma + mb == 24:
                        hits.append({
                            "kind": "per_pair_forward",
                            "scheme": scheme, "alpha": alpha_name,
                            "keyword": kw, "op": op, "matches": 24,
                        })

    return {
        "configs_tested": configs,
        "best_match": best_match,
        "best_info": best_info,
        "hits_count": len(hits),
        "hits": hits[:20],
    }


def solve_model3_periodic_digits(
    ct: str,
    periods: range = range(2, 13),
    schemes: tuple[str, ...] = ("00_25", "01_26", "POLY11_55"),
    alphas: tuple[str, ...] = ("STD", "KRY"),
) -> dict[str, Any]:
    """Mathematically exact backtracking over periodic decimal digit keys p=2..12
    for 194-digit base-10 carry arithmetic with map26 / Polybius pair reduction."""
    hits: list[dict[str, Any]] = []
    configs = 0
    nodes_visited = 0

    for scheme in schemes:
        for alpha_name in alphas:
            # Preimages for each letter in ct
            preimages_cache: dict[str, list[int]] = {
                ch: _valid_2digit_preimages(ch, scheme, alpha_name) for ch in STD_ALPHABET
            }
            pa_pairs = encode_2digit("EASTNORTHEAST", scheme, alpha_name)
            pb_pairs = encode_2digit("BERLINCLOCK", scheme, alpha_name)
            ca_pre = [preimages_cache[ch] for ch in ct[21:34]]
            cb_pre = [preimages_cache[ch] for ch in ct[63:74]]

            for op in ("ADD", "SUB_AB", "SUB_BA"):
                for direction in ("RTL", "LTR"):
                    # Pair-level inverse: given p_pair (0..99), s_pair (0..99), c_in (0..1),
                    # return (k_tens, k_ones, c_out) uniquely!
                    def recover_pair_k(pv: int, sv: int, cin: int) -> tuple[int, int, int]:
                        if direction == "RTL":
                            # Standard 2-digit decimal: ones then tens, so pair acts as mod 100!
                            if op == "ADD":
                                kv = (sv - pv - cin) % 100
                                cout = (pv + kv + cin) // 100
                            elif op == "SUB_AB":
                                kv = (pv - sv - cin) % 100
                                cout = 1 if (pv - kv - cin) < 0 else 0
                            else:  # SUB_BA
                                kv = (sv + pv + cin) % 100
                                cout = 1 if (kv - pv - cin) < 0 else 0
                            return kv // 10, kv % 10, cout
                        else:
                            # LTR: tens digit first, carry to ones digit, then carry out
                            p1, p2 = pv // 10, pv % 10
                            s1, s2 = sv // 10, sv % 10
                            if op == "ADD":
                                k1 = (s1 - p1 - cin) % 10
                                cmid = (p1 + k1 + cin) // 10
                                k2 = (s2 - p2 - cmid) % 10
                                cout = (p2 + k2 + cmid) // 10
                            elif op == "SUB_AB":
                                k1 = (p1 - s1 - cin) % 10
                                cmid = 1 if (p1 - k1 - cin) < 0 else 0
                                k2 = (p2 - s2 - cmid) % 10
                                cout = 1 if (p2 - k2 - cmid) < 0 else 0
                            else:  # SUB_BA
                                k1 = (s1 + p1 + cin) % 10
                                cmid = 1 if (k1 - p1 - cin) < 0 else 0
                                k2 = (s2 + p2 + cmid) % 10
                                cout = 1 if (k2 - p2 - cmid) < 0 else 0
                            return k1, k2, cout

                    # Order of pairs in Block A (indices 21..33) and Block B (indices 63..73)
                    a_order = list(range(13)) if direction == "LTR" else list(range(12, -1, -1))
                    b_order = list(range(11)) if direction == "LTR" else list(range(10, -1, -1))

                    # Precompute valid transitions per pair in Block A for cin in {0, 1}
                    a_trans = []
                    for idx_a in a_order:
                        pos = 21 + idx_a
                        pv = pa_pairs[idx_a]
                        by_cin = []
                        for cin in (0, 1):
                            by_cin.append([recover_pair_k(pv, sv, cin) for sv in ca_pre[idx_a]])
                        a_trans.append((2 * pos, 2 * pos + 1, by_cin))

                    b_trans = []
                    for idx_b in b_order:
                        pos = 63 + idx_b
                        pv = pb_pairs[idx_b]
                        by_cin = []
                        for cin in (0, 1):
                            by_cin.append([recover_pair_k(pv, sv, cin) for sv in cb_pre[idx_b]])
                        b_trans.append((2 * pos, 2 * pos + 1, by_cin))

                    for p in periods:
                        configs += 1
                        key = [-1] * p
                        found_keys: list[str] = []

                        def check_block_b(step: int, cin: int) -> bool:
                            if step == 11:
                                return True
                            d1_pos, d2_pos, by_cin = b_trans[step]
                            k1_need = key[d1_pos % p]
                            k2_need = key[d2_pos % p]
                            for k1, k2, cout in by_cin[cin]:
                                if k1 == k1_need and k2 == k2_need:
                                    if check_block_b(step + 1, cout):
                                        return True
                            return False

                        def dfs_a(step: int, cin: int) -> None:
                            nonlocal nodes_visited
                            nodes_visited += 1
                            if step == 13:
                                # All p key digits are guaranteed assigned since 26 digits >= 12!
                                if check_block_b(0, 0) or check_block_b(0, 1):
                                    found_keys.append("".join(str(d) for d in key))
                                return
                            d1_pos, d2_pos, by_cin = a_trans[step]
                            r1 = d1_pos % p
                            r2 = d2_pos % p
                            cur1 = key[r1]
                            cur2 = key[r2]
                            for k1, k2, cout in by_cin[cin]:
                                if cur1 != -1 and cur1 != k1:
                                    continue
                                if cur2 != -1 and cur2 != k2:
                                    continue
                                if r1 == r2 and k1 != k2:
                                    continue
                                key[r1] = k1
                                key[r2] = k2
                                dfs_a(step + 1, cout)
                                key[r1] = cur1
                                key[r2] = cur2

                        for ca in (0, 1):
                            dfs_a(0, ca)

                        if found_keys:
                            unique_keys = sorted(set(found_keys))
                            hits.append({
                                "scheme": scheme,
                                "alpha": alpha_name,
                                "op": op,
                                "dir": direction,
                                "period": p,
                                "keys_count": len(unique_keys),
                                "sample_keys": unique_keys[:5],
                            })

    return {
        "configs_tested": configs,
        "nodes_visited": nodes_visited,
        "hits_count": len(hits),
        "hits": hits[:20],
    }


def run_model3(ct: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    kw_res = solve_model3_keywords(ct)
    per_res = solve_model3_periodic_digits(ct, range(2, 13))
    elapsed = time.perf_counter() - t0
    return {
        "model": "Model 3: 2-Digit Decimal Carry Arithmetic (00..25 / 01..26 / Polybius 11..55)",
        "keywords_scan": kw_res,
        "periodic_digits_scan": per_res,
        "elapsed_sec": round(elapsed, 3),
    }


# =============================================================================
# MODEL 4: VIC-Style Chain Addition (Lagged Fibonacci mod 10 & Carry-Propagating)
# =============================================================================

def vic_chain_generate_batch(
    seeds: np.ndarray,  # shape (B, m), dtype int16, values 0..9
    total_len: int,
    rule: str,          # "VIC" (t-m, t-m+1) or "FIB" (t-m, t-1)
    with_carry: bool,
) -> np.ndarray:
    """Vectorized generation of `total_len` digits from a batch of seeds."""
    B, m = seeds.shape
    out = np.empty((B, total_len), dtype=np.int16)
    out[:, :m] = seeds
    carry = np.zeros(B, dtype=np.int16)
    for t in range(m, total_len):
        a = out[:, t - m]
        b = out[:, t - m + 1] if rule == "VIC" else out[:, t - 1]
        if with_carry:
            s = a + b + carry
            out[:, t] = s % 10
            carry = s // 10
        else:
            out[:, t] = (a + b) % 10
    return out


def _keyword_to_digit_seeds(kw: str) -> list[tuple[str, list[int]]]:
    """Convert keyword into VIC-style alphabetical ranking digits and A=0/1 decimal digits (len 4..10)."""
    seeds: list[tuple[str, list[int]]] = []
    # 1. VIC alphabetical rank (1..len, mod 10)
    if 4 <= len(kw) <= 10:
        order = sorted(range(len(kw)), key=lambda i: (kw[i], i))
        ranks = [0] * len(kw)
        for rank_idx, pos in enumerate(order):
            ranks[pos] = (rank_idx + 1) % 10
        seeds.append((f"vic_rank:{kw}", ranks))
    # 2. 2-digit A=00..25 truncated to 8 or 10 digits
    dig0 = [d for ch in kw for d in divmod(ALPHA_IDX["STD"][ch], 10)]
    if len(dig0) >= 6:
        seeds.append((f"a00_8:{kw}", dig0[: min(8, len(dig0))]))
    # 3. 2-digit A=01..26 truncated to 8 or 10 digits
    dig1 = [d for ch in kw for d in divmod(ALPHA_IDX["STD"][ch] + 1, 10)]
    if len(dig1) >= 6:
        seeds.append((f"a01_8:{kw}", dig1[: min(8, len(dig1))]))
    return seeds


def scan_vic_batch(
    ct: str,
    seeds: np.ndarray,
    seed_labels: list[str] | None,
    rules: tuple[str, ...],
    carry_modes: tuple[bool, ...],
    start_offsets: tuple[str, ...],
    key_widths: tuple[int, ...],
    threshold: int = 12,
) -> dict[str, Any]:
    """Vectorized crib scan for a batch of equal-length seeds."""
    B, m = seeds.shape
    crib_pos = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)

    # Precompute target key values for each (alpha, cipher_mode) at the 24 crib positions
    # Vig:  P = (C - K) % 26  => K = (C - P) % 26
    # Beau: P = (K - C) % 26  => K = (C + P) % 26
    # Var:  P = (C + K) % 26  => K = (P - C) % 26
    targets: list[tuple[str, str, np.ndarray]] = []
    for alpha_name in ("STD", "KRY"):
        idx = ALPHA_IDX[alpha_name]
        c_arr = np.array([idx[ct[i]] for i in crib_pos], dtype=np.int16)
        p_arr = np.array([idx[CRIB_CHARS[i]] for i in crib_pos], dtype=np.int16)
        targets.append((alpha_name, "Vig", (c_arr - p_arr) % 26))
        targets.append((alpha_name, "Beau", (c_arr + p_arr) % 26))
        targets.append((alpha_name, "Var", (p_arr - c_arr) % 26))

    best_score = -1
    best_record: dict[str, Any] | None = None
    hits: list[dict[str, Any]] = []
    configs = 0

    for rule in rules:
        for with_carry in carry_modes:
            max_need = m + 2 * N
            digs = vic_chain_generate_batch(seeds, max_need, rule, with_carry)
            for start_mode in start_offsets:
                off = 0 if start_mode == "include_seed" else m
                for kw_width in key_widths:
                    if kw_width == 1:
                        ks = digs[:, off + crib_pos]  # shape (B, 24), values 0..9
                    else:
                        d1 = digs[:, off + 2 * crib_pos]
                        d2 = digs[:, off + 2 * crib_pos + 1]
                        ks = (10 * d1 + d2) % 26      # shape (B, 24), values 0..25

                    for alpha_name, cmode, targ in targets:
                        configs += B
                        matches = np.sum(ks == targ[None, :], axis=1)
                        max_idx = int(np.argmax(matches))
                        max_val = int(matches[max_idx])
                        if max_val > best_score:
                            best_score = max_val
                            s_lbl = (
                                seed_labels[max_idx]
                                if seed_labels is not None
                                else "".join(str(int(x)) for x in seeds[max_idx])
                            )
                            # Reconstruct full plaintext for best record
                            if kw_width == 1:
                                full_k = digs[max_idx, off : off + N]
                            else:
                                full_k = (
                                    10 * digs[max_idx, off : off + 2 * N : 2]
                                    + digs[max_idx, off + 1 : off + 2 * N : 2]
                                ) % 26
                            pt = _decrypt_with_key_array(ct, full_k, alpha_name, cmode)
                            best_record = {
                                "seed": s_lbl,
                                "rule": rule,
                                "with_carry": with_carry,
                                "start_mode": start_mode,
                                "key_width": kw_width,
                                "alpha": alpha_name,
                                "cipher_mode": cmode,
                                "crib_matches": max_val,
                                "plaintext": pt,
                                "metrics": non_crib_metrics(pt),
                            }
                        if max_val >= threshold:
                            for bi in np.where(matches >= threshold)[0]:
                                bi_int = int(bi)
                                s_lbl = (
                                    seed_labels[bi_int]
                                    if seed_labels is not None
                                    else "".join(str(int(x)) for x in seeds[bi_int])
                                )
                                if kw_width == 1:
                                    full_k = digs[bi_int, off : off + N]
                                else:
                                    full_k = (
                                        10 * digs[bi_int, off : off + 2 * N : 2]
                                        + digs[bi_int, off + 1 : off + 2 * N : 2]
                                    ) % 26
                                pt = _decrypt_with_key_array(ct, full_k, alpha_name, cmode)
                                hits.append({
                                    "seed": s_lbl,
                                    "rule": rule,
                                    "with_carry": with_carry,
                                    "start_mode": start_mode,
                                    "key_width": kw_width,
                                    "alpha": alpha_name,
                                    "cipher_mode": cmode,
                                    "crib_matches": int(matches[bi_int]),
                                    "plaintext": pt,
                                    "metrics": non_crib_metrics(pt),
                                })

    return {
        "configs_tested": configs,
        "best_score": best_score,
        "best_record": best_record,
        "hits_ge_threshold": len(hits),
        "hits": hits[:20],
    }


def _decrypt_with_key_array(ct: str, key_arr: np.ndarray, alpha_name: str, cmode: str) -> str:
    idx = ALPHA_IDX[alpha_name]
    alpha = ALPHABETS[alpha_name]
    out: list[str] = []
    for i, ch in enumerate(ct):
        cv = idx[ch]
        kv = int(key_arr[i])
        if cmode == "Vig":
            pv = (cv - kv) % 26
        elif cmode == "Beau":
            pv = (kv - cv) % 26
        elif cmode == "Var":
            pv = (cv + kv) % 26
        else:
            raise ValueError(cmode)
        out.append(alpha[pv])
    return "".join(out)


def _encrypt_with_key_array(pt: str, key_arr: np.ndarray, alpha_name: str, cmode: str) -> str:
    idx = ALPHA_IDX[alpha_name]
    alpha = ALPHABETS[alpha_name]
    out: list[str] = []
    for i, ch in enumerate(pt):
        pv = idx[ch]
        kv = int(key_arr[i])
        if cmode == "Vig":
            cv = (pv + kv) % 26
        elif cmode == "Beau":
            cv = (kv - pv) % 26
        elif cmode == "Var":
            cv = (pv - kv) % 26
        else:
            raise ValueError(cmode)
        out.append(alpha[cv])
    return "".join(out)


def run_model4(ct: str) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 4A: Important dates/numbers + keyword-derived seeds (grouped by seed length)
    by_len: dict[int, tuple[list[list[int]], list[str]]] = {}
    for s in IMPORTANT_SEEDS:
        digs = [int(c) for c in s]
        by_len.setdefault(len(digs), ([], []))
        by_len[len(digs)][0].append(digs)
        by_len[len(digs)][1].append(f"date:{s}")
    for kw in KEYWORDS:
        for lbl, digs in _keyword_to_digit_seeds(kw):
            if 4 <= len(digs) <= 10:
                by_len.setdefault(len(digs), ([], []))
                by_len[len(digs)][0].append(digs)
                by_len[len(digs)][1].append(lbl)

    named_configs = 0
    named_best_score = -1
    named_best: dict[str, Any] | None = None
    named_hits: list[dict[str, Any]] = []
    for m, (seed_list, labels) in sorted(by_len.items()):
        arr = np.array(seed_list, dtype=np.int16)
        res = scan_vic_batch(
            ct, arr, labels,
            rules=("VIC", "FIB"),
            carry_modes=(False, True),
            start_offsets=("include_seed", "after_seed"),
            key_widths=(1, 2),
            threshold=12,
        )
        named_configs += res["configs_tested"]
        if res["best_score"] > named_best_score:
            named_best_score = res["best_score"]
            named_best = res["best_record"]
        named_hits.extend(res["hits"])

    # 4B: Exhaustive all 4-digit seeds 0000..9999
    nums4 = np.arange(10000, dtype=np.int32)
    seeds4 = np.stack(
        [(nums4 // 1000) % 10, (nums4 // 100) % 10, (nums4 // 10) % 10, nums4 % 10],
        axis=1,
    ).astype(np.int16)
    res4 = scan_vic_batch(
        ct, seeds4, None,
        rules=("VIC", "FIB"),
        carry_modes=(False, True),
        start_offsets=("include_seed", "after_seed"),
        key_widths=(1, 2),
        threshold=12,
    )

    # 4C: Exhaustive all 5-digit seeds 00000..99999 (classic 5-digit VIC rule, mod10 & carry)
    nums5 = np.arange(100000, dtype=np.int32)
    seeds5 = np.stack(
        [
            (nums5 // 10000) % 10,
            (nums5 // 1000) % 10,
            (nums5 // 100) % 10,
            (nums5 // 10) % 10,
            nums5 % 10,
        ],
        axis=1,
    ).astype(np.int16)
    res5 = scan_vic_batch(
        ct, seeds5, None,
        rules=("VIC",),
        carry_modes=(False, True),
        start_offsets=("include_seed", "after_seed"),
        key_widths=(1, 2),
        threshold=12,
    )

    # Run 200-shuffle negative control on the overall best Model 4 candidate
    overall_best = max(
        [x for x in (named_best, res4["best_record"], res5["best_record"]) if x is not None],
        key=lambda r: r["crib_matches"],
    )
    neg_ctrl = shuffle_negative_control(overall_best["plaintext"], n_shuffles=200)

    elapsed = time.perf_counter() - t0
    return {
        "model": "Model 4: VIC-Style Chain Addition (mod 10 & Carry-Propagating)",
        "named_seeds_scan": {
            "configs_tested": named_configs,
            "best_score": named_best_score,
            "best_record": named_best,
            "hits_ge_12": len(named_hits),
        },
        "exhaustive_4digit_scan": res4,
        "exhaustive_5digit_vic_scan": res5,
        "overall_best_negative_control": neg_ctrl,
        "elapsed_sec": round(elapsed, 3),
    }


# =============================================================================
# PLANTED SYNTHETIC POSITIVE TESTS (MUST PASS 100% WITH ASSERTIONS)
# =============================================================================

def run_synthetic_positive_tests() -> dict[str, Any]:
    """Verify all 4 models detect and recover planted synthetic ciphertexts with 100% accuracy."""
    summary: dict[str, Any] = {}

    # --- Test 1a: Model 1 pure base-26 carry ADD, RTL, KRY, p=7 (KRYPTOS) ---
    k1a = [ALPHA_IDX["KRY"][ch] for ch in "KRYPTOS"]
    ct1a = base26_carry_encrypt(PLANTED_PT, k1a, "KRY", "ADD", "RTL", c0=0)
    hits1a = solve_model1_aligned(ct1a, range(1, 15))
    matched1a = [
        h for h in hits1a
        if h["alpha"] == "KRY" and h["op"] == "ADD" and h["dir"] == "RTL"
        and h["period"] == 7 and h.get("key") == "KRYPTOS" and h.get("plaintext") == PLANTED_PT
    ]
    assert len(matched1a) == 1, f"Model 1a synthetic positive failed: {hits1a}"

    # --- Test 1b: Model 1 pure base-26 carry SUB_PK, LTR, STD, p=11 ---
    k1b = [ALPHA_IDX["STD"][ch] for ch in "BERLINCLOCK"]
    ct1b = base26_carry_encrypt(PLANTED_PT, k1b, "STD", "SUB_PK", "LTR", c0=0)
    hits1b = solve_model1_aligned(ct1b, range(1, 15))
    matched1b = [
        h for h in hits1b
        if h["alpha"] == "STD" and h["op"] == "SUB_PK" and h["dir"] == "LTR"
        and h["period"] == 11 and h.get("key") == "BERLINCLOCK" and h.get("plaintext") == PLANTED_PT
    ]
    assert len(matched1b) == 1, f"Model 1b synthetic positive failed: {hits1b}"

    # --- Test 1c: Model 1 Sub-then-Trans (w=5, perm=(2,0,4,1,3), p=6, ADD, RTL) ---
    perm1c = (2, 0, 4, 1, 3)
    k1c = [ALPHA_IDX["STD"][ch] for ch in "SHADOW"]
    m1c = base26_carry_encrypt(PLANTED_PT, k1c, "STD", "ADD", "RTL", c0=0)
    ct1c = columnar_encrypt(m1c, perm1c)
    hits1c = solve_model1_aligned(columnar_decrypt(ct1c, perm1c), range(2, 11))
    assert any(h.get("key") == "SHADOW" and h.get("plaintext") == PLANTED_PT for h in hits1c)

    # --- Test 1d: Model 1 Trans-then-Sub (w=4, perm=(3,1,0,2), p=5, SUB_KP, LTR) ---
    perm1d = (3, 1, 0, 2)
    k1d = [ALPHA_IDX["KRY"][ch] for ch in "CLOCK"]
    t1d = columnar_encrypt(PLANTED_PT, perm1d)
    ct1d = base26_carry_encrypt(t1d, k1d, "KRY", "SUB_KP", "LTR", c0=0)
    hits1d = solve_model1_trans_then_sub_single(ct1d, perm1d, range(2, 11))
    assert any(h.get("key") == "CLOCK" and h.get("plaintext") == PLANTED_PT for h in hits1d)
    summary["model1"] = "PASS (pure ADD RTL p=7, SUB_PK LTR p=11, Sub-then-Trans w=5, Trans-then-Sub w=4)"

    # --- Test 2a: Model 2 PT-autokey ADD, lag=1, LTR, STD, serial carry ---
    ct2a = autokey_carry_encrypt(PLANTED_PT, [3], "STD", "PT", "ADD", "LTR", "serial", k_offset=0)
    res2a = solve_model2(ct2a, lags=range(1, 4), k_offsets=range(0, 1))
    assert any(
        h["alpha"] == "STD" and h["dir"] == "LTR" and h["feedback"] == "PT"
        and h["op"] == "ADD" and h["carry_mode"] == "serial" and h["lag"] == 1
        for h in res2a["hits"]
    ), f"Model 2a failed: {res2a}"

    # --- Test 2b: Model 2 CT-autokey SUB_PF, lag=5, RTL, KRY, serial carry ---
    ct2b = autokey_carry_encrypt(PLANTED_PT, [1, 4, 2, 0, 7], "KRY", "CT", "SUB_PF", "RTL", "serial", k_offset=0)
    res2b = solve_model2(ct2b, lags=range(4, 7), k_offsets=range(0, 1))
    assert any(
        h["alpha"] == "KRY" and h["dir"] == "RTL" and h["feedback"] == "CT"
        and h["op"] == "SUB_PF" and h["carry_mode"] == "serial" and h["lag"] == 5
        for h in res2b["hits"]
    ), f"Model 2b failed: {res2b}"

    # --- Test 2c: Model 2 PT-autokey ADD, lag=7, LTR, STD, lagged carry ---
    ct2c = autokey_carry_encrypt(PLANTED_PT, [2, 5, 1, 9, 0, 4, 8], "STD", "PT", "ADD", "LTR", "lagged", k_offset=0)
    res2c = solve_model2(ct2c, lags=range(6, 9), k_offsets=range(0, 1))
    assert any(
        h["alpha"] == "STD" and h["dir"] == "LTR" and h["feedback"] == "PT"
        and h["op"] == "ADD" and h["carry_mode"] == "lagged" and h["lag"] == 7
        for h in res2c["hits"]
    ), f"Model 2c failed: {res2c}"
    summary["model2"] = "PASS (PT-autokey serial lag=1, CT-autokey serial RTL lag=5, PT-autokey lagged lag=7)"

    # --- Test 3a: Model 3 194-digit decimal carry ADD, RTL, 00_25 STD, keyword KRYPTOS ---
    ct3a = model3_keyword_encrypt(PLANTED_PT, "KRYPTOS", "00_25", "STD", "ADD", "RTL", "full194_carry", shift=0)
    res3a = solve_model3_keywords(ct3a)
    assert any(
        h["kind"] == "forward_encrypt" and h["scheme"] == "00_25" and h["alpha"] == "STD"
        and h["keyword"] == "KRYPTOS" and h["op"] == "ADD" and h["dir"] == "RTL"
        and h["mode"] == "full194_carry" and h["shift"] == 0 and h["matches"] == 24
        for h in res3a["hits"]
    ), f"Model 3a failed: {res3a['best_info']}"

    # --- Test 3b: Model 3 exact periodic digit key p=7 (3141592), 01_26 STD, ADD, RTL ---
    p_dig3b = pairs_to_digits(encode_2digit(PLANTED_PT, "01_26", "STD"))
    k_pat = [3, 1, 4, 1, 5, 9, 2]
    k_dig3b = [k_pat[i % 7] for i in range(2 * N)]
    c_dig3b = decimal_194_arith(p_dig3b, k_dig3b, "ADD", "RTL", with_carry=True, c0=0)
    ct3b = "".join(decode_2digit_val(v, "01_26", "STD") for v in digits_to_pairs(c_dig3b))
    res3b = solve_model3_periodic_digits(ct3b, periods=range(7, 8), schemes=("01_26",), alphas=("STD",))
    assert any(
        h["op"] == "ADD" and h["dir"] == "RTL" and "3141592" in h["sample_keys"]
        for h in res3b["hits"]
    ), f"Model 3b failed: {res3b}"

    # --- Test 3c: Model 3 Polybius 11..55, 194-digit carry SUB_AB, LTR, keyword BERLIN ---
    ct3c = model3_keyword_encrypt(PLANTED_PT, "BERLIN", "POLY11_55", "STD", "SUB_AB", "LTR", "full194_carry", shift=0)
    res3c = solve_model3_keywords(ct3c)
    assert any(
        h["kind"] == "forward_encrypt" and h["scheme"] == "POLY11_55" and h["alpha"] == "STD"
        and h["keyword"] == "BERLIN" and h["op"] == "SUB_AB" and h["dir"] == "LTR"
        and h["matches"] == 24
        for h in res3c["hits"]
    ), f"Model 3c failed: {res3c['best_info']}"
    summary["model3"] = "PASS (194-digit carry KRYPTOS 00_25, exact periodic p=7 '3141592' 01_26, Polybius 11..55 BERLIN)"

    # --- Test 4a: Model 4 4-digit seed '1989', carry VIC, 2-digit mod 26, KRY Beaufort ---
    seed4a = np.array([[1, 9, 8, 9]], dtype=np.int16)
    digs4a = vic_chain_generate_batch(seed4a, 2 * N + 4, "VIC", with_carry=True)[0]
    ks4a = (10 * digs4a[0 : 2 * N : 2] + digs4a[1 : 2 * N : 2]) % 26
    ct4a = _encrypt_with_key_array(PLANTED_PT, ks4a, "KRY", "Beau")
    nums4 = np.arange(10000, dtype=np.int32)
    seeds4 = np.stack(
        [(nums4 // 1000) % 10, (nums4 // 100) % 10, (nums4 // 10) % 10, nums4 % 10],
        axis=1,
    ).astype(np.int16)
    res4a = scan_vic_batch(
        ct4a, seeds4, None,
        rules=("VIC",), carry_modes=(True,), start_offsets=("include_seed",),
        key_widths=(2,), threshold=24,
    )
    assert any(
        h["seed"] == "1989" and h["alpha"] == "KRY" and h["cipher_mode"] == "Beau"
        and h["plaintext"] == PLANTED_PT
        for h in res4a["hits"]
    ), f"Model 4a failed: {res4a}"

    # --- Test 4b: Model 4 8-digit date seed '19891109', mod-10 VIC, 1-digit shift, STD Vig ---
    seed4b = np.array([[1, 9, 8, 9, 1, 1, 0, 9]], dtype=np.int16)
    digs4b = vic_chain_generate_batch(seed4b, N + 8, "VIC", with_carry=False)[0]
    ks4b = digs4b[8 : 8 + N]
    ct4b = _encrypt_with_key_array(PLANTED_PT, ks4b, "STD", "Vig")
    res4b = scan_vic_batch(
        ct4b, seed4b, ["date:19891109"],
        rules=("VIC",), carry_modes=(False,), start_offsets=("after_seed",),
        key_widths=(1,), threshold=24,
    )
    assert any(
        h["seed"] == "date:19891109" and h["alpha"] == "STD" and h["cipher_mode"] == "Vig"
        and h["plaintext"] == PLANTED_PT
        for h in res4b["hits"]
    ), f"Model 4b failed: {res4b}"
    summary["model4"] = "PASS (4-digit '1989' carry VIC 2-digit KRY Beau, 8-digit '19891109' mod10 VIC 1-digit STD Vig)"

    return summary


def main() -> None:
    t_total = time.perf_counter()
    print("=== Milestone 2: Carry-Propagating Arithmetic & Chain-Addition Ciphers ===")

    print("[0/4] Running planted synthetic positive tests...")
    synth = run_synthetic_positive_tests()
    for k, v in synth.items():
        print(f"  {k}: {v}")

    print("[1/4] Running Model 1 (Base-26 Carry Periodic p=1..20 + Columnar Transposition w=2..6)...")
    m1 = run_model1(K4_CIPHERTEXT)
    print(f"  Done in {m1['elapsed_sec']}s | pure hits: {m1['pure_hits_count']} | trans hits: {m1['trans_hits_count']}")

    print("[2/4] Running Model 2 (Base-26 Carry Autokey lag=1..12, k=0..25)...")
    m2 = solve_model2(K4_CIPHERTEXT, lags=range(1, 13), k_offsets=range(0, 26))
    print(f"  Done in {m2['elapsed_sec']}s | configs: {m2['configs_tested']} | hits: {m2['hits_count']}")

    print("[3/4] Running Model 3 (2-Digit Decimal Carry Arithmetic: Keywords + Exact Periodic p=2..12)...")
    m3 = run_model3(K4_CIPHERTEXT)
    print(
        f"  Done in {m3['elapsed_sec']}s | kw best: {m3['keywords_scan']['best_match']}/24 "
        f"| kw hits: {m3['keywords_scan']['hits_count']} "
        f"| periodic hits: {m3['periodic_digits_scan']['hits_count']} "
        f"(nodes: {m3['periodic_digits_scan']['nodes_visited']})"
    )

    print("[4/4] Running Model 4 (VIC Chain Addition: Dates/Keywords + 4-digit + 5-digit)...")
    m4 = run_model4(K4_CIPHERTEXT)
    print(
        f"  Done in {m4['elapsed_sec']}s | named best: {m4['named_seeds_scan']['best_score']}/24 "
        f"| 4-digit best: {m4['exhaustive_4digit_scan']['best_score']}/24 "
        f"| 5-digit best: {m4['exhaustive_5digit_vic_scan']['best_score']}/24"
    )

    # If any Model 1, 2, or 3 hit has a full plaintext, run 200-shuffle negative control on it
    extra_neg_controls: list[dict[str, Any]] = []
    for src_name, hit_list in [
        ("Model 1 pure", m1["pure_hits"]),
        ("Model 1 trans", m1["trans_hits"]),
        ("Model 3 kw", m3["keywords_scan"]["hits"]),
    ]:
        for h in hit_list[:5]:
            if "plaintext" in h:
                extra_neg_controls.append({
                    "source": src_name,
                    "candidate_info": {k: v for k, v in h.items() if k != "plaintext"},
                    "negative_control": shuffle_negative_control(h["plaintext"], n_shuffles=200),
                })

    total_elapsed = round(time.perf_counter() - t_total, 3)
    results = {
        "total_elapsed_sec": total_elapsed,
        "synthetic_positive_tests": synth,
        "model1": m1,
        "model2": m2,
        "model3": m3,
        "model4": m4,
        "extra_negative_controls": extra_neg_controls,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll done in {total_elapsed}s. Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
