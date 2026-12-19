"""Literary & Paper-and-Pencil Techniques Lab — Round 4 (Exp 16–20).

Tests 5 more distinct literary, physical, mechanical, and heuristic ideas:

  Exp 16: Sanborn-Vocabulary Quagmire IV (two distinct keyed alphabets for PT & CT,
          e.g., KRYPTOS x BERLINCLOCK, PALIMPSEST x ABSCISSA, misspellings) x periodic Sub
  Exp 17: Card-Shuffle Transpositions (Faro out/in, Monge, Milk/Klondike shuffles
          iterated 1..20 times + cuts) x periodic Sub
  Exp 18: 1989 Physical-World Alphabets & Codes: QWERTY typewriter keyboard alphabet,
          Dvorak, Morse-code-length shifts, telephone keypad (T9), Scrabble values
  Exp 19: Analog Clock Multi-Hand Gear Cipher (Hour/Minute/Second hand combined
          shifts with 12/24/60-based gear ratios) x Transposition
  Exp 20: Literary-Guided Hill-Climbing (unknown columnar transposition w=7..13
          x periodic Sub p=4..9, guided by 24 official cribs + literary soft-crib
          bonus for 'THE' before BERLINCLOCK & English monogram/IoC fitness)
"""

from __future__ import annotations

import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
E_MASK = CRIB_POS < 40
B_MASK = CRIB_POS >= 40

ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def columnar_perm(n: int, col_order: list[int]) -> list[int]:
    w = len(col_order)
    rows = (n + w - 1) // w
    perm: list[int] = []
    for col in col_order:
        for r in range(rows):
            idx = r * w + col
            if idx < n:
                perm.append(idx)
    return perm


def keyword_col_order(keyword: str) -> list[int]:
    return [i for _, i in sorted((ch, i) for i, ch in enumerate(keyword.upper()))]


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


def eval_perm_periodic(perm: list[int], periods: range, order: str = "both") -> dict:
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}
    pos_ct = np.array(perm, dtype=np.int32)
    crib_ct_pos = pos_ct[CRIB_POS]
    eval_count = 0

    key_pos_options = []
    if order in ("trans_sub", "both"):
        key_pos_options.append(("T->S", crib_ct_pos))
    if order in ("sub_trans", "both"):
        key_pos_options.append(("S->T", CRIB_POS))

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_at_crib = ct_all[crib_ct_pos]
        pt_at_crib = PT_CRIB_NUM[alpha_name]
        for mode in MODES:
            req_k = (ct_at_crib - pt_at_crib) % 26 if mode == "vig" else ((ct_at_crib + pt_at_crib) % 26 if mode == "beau" else (pt_at_crib - ct_at_crib) % 26)
            for tag, kpos_crib in key_pos_options:
                for p in periods:
                    eval_count += 1
                    residues = kpos_crib % p
                    total_match = 0
                    key = np.zeros(p, dtype=np.int16)
                    for r in range(p):
                        mask = residues == r
                        if np.any(mask):
                            bc = np.bincount(req_k[mask], minlength=26)
                            kv = int(np.argmax(bc))
                            key[r] = kv
                            total_match += int(bc[kv])
                    if total_match >= best["matches"]:
                        cv_key = np.full(p, -1, dtype=np.int16)
                        for r in range(p):
                            m_e = (residues == r) & E_MASK
                            if np.any(m_e):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[m_e], minlength=26)))
                        cv_hits = sum(
                            1 for idx_c in range(24)
                            if B_MASK[idx_c] and cv_key[residues[idx_c]] == req_k[idx_c]
                        )
                        if (total_match, cv_hits) > (best["matches"], best["cv"]):
                            if tag == "T->S":
                                mid = decrypt_array(ct_all, key, mode)
                                pt_arr = mid[pos_ct]
                            else:
                                ks = key[np.arange(N) % p]
                                ct_re = ct_all[pos_ct]
                                pt_arr = (ct_re - ks) % 26 if mode == "vig" else ((ks - ct_re) % 26 if mode == "beau" else (ct_re + ks) % 26)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": total_match,
                                "cv": cv_hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "ll": round(monogram_log_likelihood(pt_str), 4),
                                "meta": f"{alpha_name}/{mode}/{tag}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }
    best["evals"] = eval_count
    return best


# ---------------------------------------------------------------------------
# Exp 16: Sanborn-Vocabulary Quagmire IV (2 distinct keyed alphabets)
# ---------------------------------------------------------------------------

def run_exp16() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    seed_words = [
        "", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
        "EASTNORTHEAST", "WELTZEITUHR", "ALEXANDERPLATZ", "IQLUSION", "UNDERGRUUND",
        "DESPARATLY", "LAYERTWO", "ANTIPODES", "POINT", "COMPASS", "LODESTONE",
        "SHADOWFORCES", "LUCIDMEMORY", "TUTANKHAMEN", "SANBORN", "SCHEIDT",
    ]
    keyed_alphas = [(w or "STD", make_keyed_alphabet(w) if w else STD_ALPHABET) for w in seed_words]
    ct_by_a = {name: np.array([{c: i for i, c in enumerate(a)}[ch] for ch in K4_CIPHERTEXT], dtype=np.int16) for name, a in keyed_alphas}
    pt_by_a = {name: np.array([{c: i for i, c in enumerate(a)}[ch] for ch in CRIB_LIST], dtype=np.int16) for name, a in keyed_alphas}
    alpha_map = dict(keyed_alphas)

    # All 23 x 23 = 529 (PT_alpha, CT_alpha) pairs x 3 modes x periods 1..11
    for pt_name, _ in keyed_alphas:
        pt_c = pt_by_a[pt_name]
        pt_alpha = alpha_map[pt_name]
        for ct_name, _ in keyed_alphas:
            ct_all = ct_by_a[ct_name]
            ct_c = ct_all[CRIB_POS]
            for mode in MODES:
                req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                for p in range(1, 12):
                    total_evals += 1
                    res = CRIB_POS % p
                    hits = 0
                    for r in range(p):
                        m = res == r
                        if np.any(m):
                            hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                    if hits >= max(best["matches"], 16):
                        cv_key = np.full(p, -1, dtype=np.int16)
                        key = np.zeros(p, dtype=np.int16)
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                key[r] = int(np.argmax(np.bincount(req_k[m], minlength=26)))
                            me = m & E_MASK
                            if np.any(me):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                        cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                        if (hits, cv) > (best["matches"], best["cv"]):
                            pt_arr = decrypt_array(ct_all, key, mode)
                            pt_str = "".join(pt_alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "cv": cv,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"Q4(PT={pt_name},CT={ct_name})/{mode}/p={p}",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 16: Sanborn-Vocabulary Quagmire IV (529 Two-Alphabet Pairs)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 17: Card-Shuffle Transpositions (Faro, Monge, Milk) x Periodic Sub
# ---------------------------------------------------------------------------

def faro_shuffle(deck: list[int], in_shuffle: bool = False) -> list[int]:
    mid = (len(deck) + (0 if in_shuffle else 1)) // 2
    left, right = deck[:mid], deck[mid:]
    out: list[int] = []
    if in_shuffle:
        for a, b in itertools.zip_longest(right, left):
            if a is not None:
                out.append(a)
            if b is not None:
                out.append(b)
    else:
        for a, b in itertools.zip_longest(left, right):
            if a is not None:
                out.append(a)
            if b is not None:
                out.append(b)
    return out


def monge_shuffle(deck: list[int], top_first: bool = True) -> list[int]:
    out = [deck[0]]
    for i, card in enumerate(deck[1:], start=1):
        if (i % 2 == 1) ^ (not top_first):
            out.insert(0, card)
        else:
            out.append(card)
    return out


def milk_shuffle(deck: list[int]) -> list[int]:
    d = list(deck)
    out: list[int] = []
    while len(d) >= 2:
        out.extend([d.pop(0), d.pop()])
    if d:
        out.append(d[0])
    return out


def run_exp17() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    perms: list[tuple[str, list[int]]] = []
    shuffle_fns = [
        ("faro_out", lambda d: faro_shuffle(d, False)),
        ("faro_in", lambda d: faro_shuffle(d, True)),
        ("monge_top", lambda d: monge_shuffle(d, True)),
        ("monge_bot", lambda d: monge_shuffle(d, False)),
        ("milk", milk_shuffle),
    ]
    for sname, sfn in shuffle_fns:
        cur = list(range(N))
        for k in range(1, 21):
            cur = sfn(cur)
            perms.append((f"{sname}_x{k}", list(cur)))
            perms.append((f"{sname}_x{k}_inv", invert_perm(cur)))
        # Also test cut-then-shuffle for key cut points (24, 31, 48, 49, 63)
        for cut in (24, 31, 48, 49, 63):
            cur = list(range(cut, N)) + list(range(0, cut))
            for k in range(1, 8):
                cur = sfn(cur)
                perms.append((f"cut{cut}_{sname}_x{k}", list(cur)))
                perms.append((f"cut{cut}_{sname}_x{k}_inv", invert_perm(cur)))

    seen = set()
    uniq = []
    for name, p in perms:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq.append((name, p))

    for name, p in uniq:
        res = eval_perm_periodic(p, range(1, 12), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best["matches"], best["cv"], best["ioc"]):
            best = {**res, "shuffle": name}

    return {
        "name": "Exp 17: Card-Shuffle Transpositions (Faro / Monge / Milk) x Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_shuffles": len(uniq),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 18: 1989 Physical-World Alphabets (QWERTY / Dvorak) & Symbolic Shifts
# ---------------------------------------------------------------------------

def run_exp18() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    phys_alphas = {
        "QWERTY": "QWERTYUIOPASDFGHJKLZXCVBNM",
        "QWERTY_REV": "QWERTYUIOPASDFGHJKLZXCVBNM"[::-1],
        "QWERTY_COL": "QAZWSXEDCRFVTGBYHNUJMIKOLP",
        "DVORAK": "PYFGCRLAOEUIDHTNSQJKXBMWVZ",
        "FREQUENCY": "ETAOINSHRDLCUMWFGYPBVKJXQZ",
    }

    # Symbolic character-property shift maps (Morse length, T9 phone keypad, Scrabble score)
    morse_len = {
        "E": 1, "T": 1, "A": 2, "I": 2, "M": 2, "N": 2,
        "D": 3, "G": 3, "K": 3, "O": 3, "R": 3, "S": 3, "U": 3, "W": 3,
        "B": 4, "C": 4, "F": 4, "H": 4, "J": 4, "L": 4, "P": 4, "Q": 4, "V": 4, "X": 4, "Y": 4, "Z": 4,
    }
    t9_map = {
        "A": 2, "B": 2, "C": 2, "D": 3, "E": 3, "F": 3, "G": 4, "H": 4, "I": 4,
        "J": 5, "K": 5, "L": 5, "M": 6, "N": 6, "O": 6, "P": 7, "Q": 7, "R": 7, "S": 7,
        "T": 8, "U": 8, "V": 8, "W": 9, "X": 9, "Y": 9, "Z": 9,
    }
    scrabble = {
        "A": 1, "E": 1, "I": 1, "O": 1, "U": 1, "L": 1, "N": 1, "S": 1, "T": 1, "R": 1,
        "D": 2, "G": 2, "B": 3, "C": 3, "M": 3, "P": 3, "F": 4, "H": 4, "V": 4, "W": 4, "Y": 4,
        "K": 5, "J": 8, "X": 8, "Q": 10, "Z": 10,
    }

    # 18A: Periodic Sub on QWERTY / Dvorak / Frequency alphabets (+ reverse & keyword columnar)
    trans_small = [("id", np.arange(N, dtype=np.int32)), ("rev", np.arange(N - 1, -1, -1, dtype=np.int32))]
    for kw in ("KRYPTOS", "BERLIN", "CLOCK", "PALIMPSEST", "ABSCISSA", "POINT"):
        p = columnar_perm(N, keyword_col_order(kw))
        trans_small.append((f"col_{kw}", np.array(p, dtype=np.int32)))
        trans_small.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))

    for aname, alpha in phys_alphas.items():
        amap = {ch: i for i, ch in enumerate(alpha)}
        ct_all = np.array([amap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        pt_c = np.array([amap[c] for c in CRIB_LIST], dtype=np.int16)
        for tname, tperm in trans_small:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            for mode in MODES:
                req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                for p in range(1, 12):
                    total_evals += 1
                    res = CRIB_POS % p
                    hits = 0
                    for r in range(p):
                        m = res == r
                        if np.any(m):
                            hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                    if hits >= max(best["matches"], 16):
                        cv_key = np.full(p, -1, dtype=np.int16)
                        key = np.zeros(p, dtype=np.int16)
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                key[r] = int(np.argmax(np.bincount(req_k[m], minlength=26)))
                            me = m & E_MASK
                            if np.any(me):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                        cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                        if (hits, cv) > (best["matches"], best["cv"]):
                            pt_arr = decrypt_array(ct_re, key, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "cv": cv,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{aname}/{tname}/{mode}/p={p}",
                                "sample": pt_str,
                            }

    # 18B: Symbolic shift streams (Morse length, T9, Scrabble of K4 CT or keywords)
    for prop_name, pmap in [("morse_len", morse_len), ("t9", t9_map), ("scrabble", scrabble)]:
        ct_prop = np.array([pmap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        # Use lag 1..10 of CT property as shift, or cumulative sum
        streams = [(f"{prop_name}_lag{lag}", np.roll(ct_prop, lag)) for lag in range(1, 11)]
        streams.append((f"{prop_name}_cumsum", np.cumsum(ct_prop) % 26))
        for aname, alpha in ALPHAS.items():
            ct_all = CT_NUM[aname]
            ct_c = ct_all[CRIB_POS]
            pt_c = PT_CRIB_NUM[aname]
            for sname, sarr in streams:
                sc = sarr[CRIB_POS]
                for mode in MODES:
                    total_evals += 26
                    diffs = (ct_c - pt_c - sc) % 26 if mode == "vig" else ((ct_c + pt_c - sc) % 26 if mode == "beau" else (pt_c - ct_c - sc) % 26)
                    bc = np.bincount(diffs, minlength=26)
                    hits = int(np.max(bc))
                    if hits > best["matches"]:
                        sh = int(np.argmax(bc))
                        pt_arr = decrypt_array(ct_all, (sarr + sh) % 26, mode)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best = {
                            "matches": hits,
                            "cv": 0,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "meta": f"{aname}/{mode}/{sname}/sh={sh}",
                            "sample": pt_str,
                        }

    return {
        "name": "Exp 18: 1989 Physical Alphabets (QWERTY/Dvorak) & Morse/T9/Scrabble Shifts",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 19: Analog Clock Multi-Hand Gear Cipher (12/24/60 Gear Ratios)
# ---------------------------------------------------------------------------

def run_exp19() -> dict:
    """Model an analog / world clock where key shift combines slow (hour) and fast (minute) hands:
       shift(i) = (c0 + a * ((i + off) // gear) + b * i) mod 26
       Testing gear in {5, 6, 12, 15, 24, 30, 60}, a in 1..11, b in 0..25, plus transpositions.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    gears = (4, 5, 6, 12, 15, 24, 30, 60)
    trans_small = [("id", np.arange(N, dtype=np.int32)), ("rev", np.arange(N - 1, -1, -1, dtype=np.int32))]
    for kw in ("BERLIN", "CLOCK", "KRYPTOS", "WELTZEITUHR"):
        p = columnar_perm(N, keyword_col_order(kw))
        trans_small.append((f"col_{kw}", np.array(p, dtype=np.int32)))

    i_arr = np.arange(N, dtype=np.int32)
    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for tname, tperm in trans_small:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            diff_v = (ct_c - pt_c) % 26
            diff_b = (ct_c + pt_c) % 26
            diff_vb = (pt_c - ct_c) % 26
            for gear in gears:
                for off in range(0, min(gear, 6)):
                    slow_c = ((CRIB_POS + off) // gear)
                    for a in (1, 2, 3, 5, 6, 12, 25):
                        a_slow = (a * slow_c) % 26
                        for b in range(0, 26):
                            hand_c = (a_slow + b * CRIB_POS) % 26
                            for mname, base_d in (("vig", diff_v), ("beau", diff_b), ("vbeau", diff_vb)):
                                total_evals += 26
                                bc = np.bincount((base_d - hand_c) % 26, minlength=26)
                                hits = int(np.max(bc))
                                if hits > best["matches"]:
                                    c0 = int(np.argmax(bc))
                                    ks = (c0 + a * ((i_arr + off) // gear) + b * i_arr) % 26
                                    pt_arr = decrypt_array(ct_re, ks.astype(np.int16), mname)
                                    pt_str = "".join(alpha[v] for v in pt_arr)
                                    best = {
                                        "matches": hits,
                                        "ioc": round(index_of_coincidence(pt_str), 5),
                                        "meta": f"{alpha_name}/{mname}/{tname}/gear={gear}/off={off}/a={a}/b={b}/c0={c0}",
                                        "sample": pt_str,
                                    }

    return {
        "name": "Exp 19: Analog Clock Multi-Hand Gear Cipher (12/24/60 Ratios) x Trans",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 20: Literary-Guided Hill-Climbing (Unknown Columnar w=7..13 x Sub)
# ---------------------------------------------------------------------------

def run_exp20() -> dict:
    """Fast stochastic 2-opt hill-climbing over unknown columnar widths w=7..13
    combined with periodic Sub p=4..9, using official 24 cribs + literary soft-crib
    ('THE' at 60..62 before BERLINCLOCK) + IoC fitness.
    """
    t0 = time.perf_counter()
    rng = random.Random(20261207)
    total_evals = 0
    best = {"matches": -1, "soft_the": 0, "cv": -1, "ioc": 0.0, "meta": ""}

    # Soft crib: indices 60, 61, 62 -> T, H, E
    ext_pos = np.concatenate([CRIB_POS, np.array([60, 61, 62], dtype=np.int32)])
    ext_pt = {
        name: np.concatenate([PT_CRIB_NUM[name], np.array([A_IDX[name][c] for c in "THE"], dtype=np.int16)])
        for name in ALPHAS
    }

    def score_order(col_order: list[int], alpha_name: str, mode: str, p: int) -> tuple[int, int, np.ndarray]:
        perm = columnar_perm(N, col_order)
        pos_ct = np.array(perm, dtype=np.int32)
        ct_c = CT_NUM[alpha_name][pos_ct[ext_pos]]
        pt_c = ext_pt[alpha_name]
        req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
        res = ext_pos % p
        # Fit key ONLY on official 24 cribs, then measure both official hits and 'THE' soft hits
        req_off = req_k[:24]
        res_off = res[:24]
        key = np.zeros(p, dtype=np.int16)
        off_hits = 0
        for r in range(p):
            m = res_off == r
            if np.any(m):
                bc = np.bincount(req_off[m], minlength=26)
                kv = int(np.argmax(bc))
                key[r] = kv
                off_hits += int(bc[kv])
        soft_hits = sum(1 for j in range(24, 27) if key[res[j]] == req_k[j])
        return off_hits, soft_hits, key

    # Run fast multi-restart hill-climbing across widths 7..13 and periods 5..8
    configs = [
        ("KRY", "vig"), ("KRY", "beau"), ("STD", "vig"), ("STD", "beau"),
    ]
    for w in range(7, 14):
        for p in (5, 6, 7, 8):
            for aname, mode in configs:
                for _restart in range(18):
                    cur = list(range(w))
                    rng.shuffle(cur)
                    cur_off, cur_soft, cur_key = score_order(cur, aname, mode, p)
                    total_evals += 1
                    cur_score = cur_off * 10 + cur_soft * 3

                    improved = True
                    steps = 0
                    while improved and steps < 15:
                        improved = False
                        steps += 1
                        # Sample random 2-opt swaps
                        for _ in range(w * 2):
                            i, j = rng.sample(range(w), 2)
                            cand = list(cur)
                            cand[i], cand[j] = cand[j], cand[i]
                            off_h, soft_h, k_cand = score_order(cand, aname, mode, p)
                            total_evals += 1
                            sc = off_h * 10 + soft_h * 3
                            if sc > cur_score:
                                cur, cur_off, cur_soft, cur_key, cur_score = cand, off_h, soft_h, k_cand, sc
                                improved = True
                                break

                    if (cur_off, cur_soft) > (best["matches"], best["soft_the"]):
                        perm = columnar_perm(N, cur)
                        pos_ct = np.array(perm, dtype=np.int32)
                        ct_re = CT_NUM[aname][pos_ct]
                        pt_arr = decrypt_array(ct_re, cur_key, mode)
                        pt_str = "".join(ALPHAS[aname][v] for v in pt_arr)
                        # Strict CV
                        ct_c = ct_re[CRIB_POS]
                        pt_c = PT_CRIB_NUM[aname]
                        req_k = (ct_c - pt_c) % 26 if mode == "vig" else (ct_c + pt_c) % 26
                        res = CRIB_POS % p
                        cv_key = np.full(p, -1, dtype=np.int16)
                        for r in range(p):
                            me = (res == r) & E_MASK
                            if np.any(me):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                        cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                        best = {
                            "matches": cur_off,
                            "soft_the": cur_soft,
                            "cv": cv,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "ll": round(monogram_log_likelihood(pt_str), 4),
                            "meta": f"{aname}/{mode}/w={w}/p={p}/col={cur}",
                            "key": "".join(ALPHAS[aname][v] for v in cur_key),
                            "sample": pt_str,
                        }

    return {
        "name": "Exp 20: Literary-Guided Hill-Climbing (Unknown Columnar w=7..13 + 'THE' Soft Crib)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp16, run_exp17, run_exp18, run_exp19, run_exp20):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 ROUND-4 EXPERIMENTS (EXP 16-20) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results4.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
