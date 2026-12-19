"""Literary & Paper-and-Pencil Techniques Lab — Round 3 (Exp 11–15).

Tests 5 further distinct paper-and-pencil / literary / symbolic hypotheses:

  Exp 11: Forward & Reverse Difference / Cumulative-Sum (Delta / CBC) Preprocessing
          x Transposition & Periodic Sub
  Exp 12: Character-Triggered Interrupted Keys (reset/advance key whenever a
          trigger letter like X, K, Q, Y, A, R, L, or any A-Z appears in CT)
          + Atbash / KRYPTOS-Reversed hybrid
  Exp 13: German Berlin-Context Keys (OSTNORDOST, MAUERFALL, WELTZEITUHR, etc.)
          & Historical-Date Gronsfeld Digit Keys (1989-11-09, 1990-10-03,
          1990-11-03, 1969-09-30) x Transposition
  Exp 14: K2 Coordinate Digits (385765770844), Compass Bearing (675 / 6750),
          Pi, Phi (Golden Ratio), and Prime-Number Gronsfeld Keys x Transposition
  Exp 15: Plaintext Moving-Sum / Lagged Digraph Mixing (P[i] +/- P[i+d] + K[i])
          & Generalized Lagged Affine Feedback (d=1..20)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


def build_small_trans_lib() -> list[tuple[str, np.ndarray]]:
    tlib: list[tuple[str, np.ndarray]] = [
        ("identity", np.arange(N, dtype=np.int32)),
        ("reverse", np.arange(N - 1, -1, -1, dtype=np.int32)),
    ]
    for kw in ("KRYPTOS", "BERLIN", "CLOCK", "PALIMPSEST", "ABSCISSA", "POINT", "WELTZEITUHR", "EASTNORTHEAST", "MAUERFALL"):
        p = columnar_perm(N, keyword_col_order(kw))
        tlib.append((f"col_{kw}", np.array(p, dtype=np.int32)))
        tlib.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))
    return tlib


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


# ---------------------------------------------------------------------------
# Exp 11: Forward & Reverse Difference / Cumulative-Sum Preprocessing x Trans
# ---------------------------------------------------------------------------

def run_exp11() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}
    tlib = build_small_trans_lib()

    for alpha_name, alpha in ALPHAS.items():
        ct_orig = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]

        # Generate preprocessed ciphertext variants:
        # 1st-order forward/backward diff/sum at lags d=1..7, plus 2nd-order diff
        pre_variants: list[tuple[str, np.ndarray]] = []
        for d in range(1, 8):
            # Forward diff: D[i] = (CT[i] - CT[i-d]) mod 26
            fwd_sub = (ct_orig - np.roll(ct_orig, d)) % 26
            fwd_add = (ct_orig + np.roll(ct_orig, d)) % 26
            bwd_sub = (ct_orig - np.roll(ct_orig, -d)) % 26
            bwd_add = (ct_orig + np.roll(ct_orig, -d)) % 26
            pre_variants.append((f"fwd_sub_d{d}", fwd_sub))
            pre_variants.append((f"fwd_add_d{d}", fwd_add))
            pre_variants.append((f"bwd_sub_d{d}", bwd_sub))
            pre_variants.append((f"bwd_add_d{d}", bwd_add))
        # 2nd order diff (d=1)
        d1 = (ct_orig - np.roll(ct_orig, 1)) % 26
        pre_variants.append(("diff2_fwd", (d1 - np.roll(d1, 1)) % 26))

        for vname, vct in pre_variants:
            for tname, tperm in tlib:
                ct_re = vct[tperm]
                ct_c = ct_re[CRIB_POS]
                for mode in MODES:
                    req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                    for p in range(1, 11):
                        total_evals += 1
                        res = CRIB_POS % p
                        hits = 0
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                        if hits >= max(best["matches"], 15):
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
                                    "meta": f"{alpha_name}/{vname}/{tname}/{mode}/p={p}",
                                    "key": "".join(alpha[v] for v in key),
                                    "sample": pt_str,
                                }

    return {
        "name": "Exp 11: Forward/Reverse Difference (Delta/CBC) Preprocessing x Trans",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 12: Character-Triggered Interrupted Keys & Atbash/Mirror-Alphabet
# ---------------------------------------------------------------------------

def run_exp12() -> dict:
    """Test ciphertext-triggered interrupted keys:
      - Whenever CT[i] is in trigger_set (each single letter A..Z, or symbolic sets
        like YAR, YARL, KRYPTOS, XQ, AEIOU, mirror-symmetric letters AHIMOTUVWXY):
          (a) reset key index to 0 (before or after encrypting i)
          (b) pause key (do not advance)
          (c) jump key by +2
    Also test Atbash (reversed STD & reversed KRYPTOS) as outer/inner layer.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    trigger_sets: list[tuple[str, set[str]]] = [(f"ch_{c}", {c}) for c in STD_ALPHABET]
    trigger_sets.extend([
        ("YAR", set("YAR")),
        ("YARL", set("YARL")),
        ("XQ", set("XQ")),
        ("KRYPTOS", set("KRYPTOS")),
        ("SYMMETRIC", set("AHIMOTUVWXY")),
        ("DOUBLES", set()),  # special: trigger when CT[i] == CT[i-1]
    ])

    schedules: list[tuple[str, np.ndarray]] = []
    for tname, tset in trigger_sets:
        for rule in ("reset_after", "reset_before", "pause", "skip2"):
            kpos = np.zeros(N, dtype=np.int32)
            idx = 0
            for i in range(N):
                trig = (i > 0 and K4_CIPHERTEXT[i] == K4_CIPHERTEXT[i - 1]) if tname == "DOUBLES" else (K4_CIPHERTEXT[i] in tset)
                if rule == "reset_before" and trig:
                    idx = 0
                kpos[i] = idx
                if rule == "reset_after" and trig:
                    idx = 0
                elif rule == "pause" and trig:
                    pass
                elif rule == "skip2" and trig:
                    idx += 2
                else:
                    idx += 1
            schedules.append((f"{tname}_{rule}", kpos))

    # Test with STD, KRY, Atbash-STD (reversed), Atbash-KRY (reversed)
    ext_alphas = {
        "STD": STD_ALPHABET,
        "KRY": KRYPTOS_ALPHABET,
        "ATB_STD": STD_ALPHABET[::-1],
        "ATB_KRY": KRYPTOS_ALPHABET[::-1],
    }

    for aname, alpha in ext_alphas.items():
        amap = {ch: i for i, ch in enumerate(alpha)}
        ct_all = np.array([amap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        ct_c = ct_all[CRIB_POS]
        pt_c = np.array([amap[c] for c in CRIB_LIST], dtype=np.int16)

        for mode in MODES:
            req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
            for sname, kpos in schedules:
                kc_pos = kpos[CRIB_POS]
                for p in range(2, 11):
                    total_evals += 1
                    res = kc_pos % p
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
                            k_full = key[kpos % p]
                            pt_arr = decrypt_array(ct_all, k_full, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "cv": cv,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{aname}/{mode}/{sname}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 12: Character-Triggered Interrupted Keys & Atbash/Mirror Hybrid",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 13: German Berlin-Context Keys & Historical-Date Gronsfeld x Trans
# ---------------------------------------------------------------------------

def run_exp13() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}
    tlib = build_small_trans_lib()

    german_keys = [
        "OSTNORDOST", "WELTZEITUHR", "URANIAWELTZEITUHR", "ALEXANDERPLATZ",
        "BERLINERMAUER", "MAUERFALL", "WIEDERVEREINIGUNG", "DEUTSCHLAND",
        "BRANDENBURGERTOR", "KURFURSTENDAMM", "MENGENLEHREUHR", "ZEITZONE",
        "SONNENUHR", "TURMUHR", "MITTERNACHT", "NORDEN", "OSTEN", "SUEDEN", "WESTEN",
        "NEUNTERNOVEMBER", "DRITTEROKTOBER", "CHECKPOINTCHARLIE", "ERICHJOHN",
        "DIETERBINNINGER", "KALTEKRIEG", "EISERNEVORHANG", "FREIHEIT",
        "ICHBINEINBERLINER", "TEARDOWNTHISWALL", "NEUNZEHNHUNDERTNEUNUNDACHTZIG",
    ]

    # Historical dates as Gronsfeld digit keys (shifts 0..9)
    date_digits = [
        ("wall_fall_891109", "19891109"),
        ("wall_fall_09111989", "09111989"),
        ("wall_fall_11091989", "11091989"),
        ("reunif_901003", "19901003"),
        ("reunif_03101990", "03101990"),
        ("dedication_901103", "19901103"),
        ("dedication_11031990", "11031990"),
        ("weltzeituhr_690930", "19690930"),
        ("weltzeituhr_30091969", "30091969"),
        ("demo_891104", "19891104"),
        ("all_dates_concat", "19690930198911091990100319901103"),
        ("wall_and_dedic", "1109198911031990"),
    ]

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]

        key_vecs: list[tuple[str, np.ndarray]] = []
        for gkw in german_keys:
            arr = np.array([amap[c] for c in gkw], dtype=np.int16)
            key_vecs.append((f"de:{gkw}", arr))
            key_vecs.append((f"de:{gkw}_rev", arr[::-1]))
        for dname, dstr in date_digits:
            arr = np.array([int(c) for c in dstr], dtype=np.int16)
            key_vecs.append((f"grons:{dname}", arr))
            key_vecs.append((f"grons:{dname}_rev", arr[::-1]))

        for tname, tperm in tlib:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            for kname, karr in key_vecs:
                m = len(karr)
                # Test all cyclic rotations of the key (0..m-1) + constant offset 0..25 via bincount!
                for rot in range(m):
                    k_full = karr[(np.arange(N) + rot) % m]
                    kc = k_full[CRIB_POS]
                    for mode in MODES:
                        total_evals += 26
                        if mode == "vig":
                            diffs = (ct_c - pt_c - kc) % 26
                        elif mode == "beau":
                            diffs = (ct_c + pt_c - kc) % 26
                        else:
                            diffs = (pt_c - ct_c - kc) % 26
                        bc = np.bincount(diffs, minlength=26)
                        sh = int(np.argmax(bc))
                        hits = int(bc[sh])
                        if hits > best["matches"]:
                            ks = (k_full + sh) % 26
                            pt_arr = decrypt_array(ct_re, ks, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "ll": round(monogram_log_likelihood(pt_str), 4),
                                "meta": f"{alpha_name}/{mode}/{tname}/{kname}/rot={rot}/sh={sh}",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 13: German Berlin-Context Keys & Historical-Date Gronsfeld x Trans",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 14: K2 Coordinates, Compass Bearing, Pi, Phi, Primes Gronsfeld x Trans
# ---------------------------------------------------------------------------

def run_exp14() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}
    tlib = build_small_trans_lib()

    pi_100 = "3141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117067"
    phi_100 = "1618033988749894848204586834365638117720309179805762862135448622705260462818902449707207204189391137"
    e_100 = "2718281828459045235360287471352662497757247093699959574966967627724076630353547594571382178525166427"

    # First 97 primes mod 26
    primes: list[int] = []
    cand = 2
    while len(primes) < N:
        if all(cand % p != 0 for p in primes if p * p <= cand):
            primes.append(cand)
        cand += 1
    primes_mod26 = np.array([p % 26 for p in primes], dtype=np.int16)
    primes_digits = "".join(str(p) for p in primes)[:N]

    num_streams: list[tuple[str, np.ndarray]] = [
        ("k2_coord_385765770844", np.array([int(c) for c in "385765770844"], dtype=np.int16)),
        ("k2_coord_3857065770844", np.array([int(c) for c in "3857065770844"], dtype=np.int16)),
        ("k2_coord_nums", np.array([38 % 26, 57 % 26, 6, 5, 77 % 26, 8, 44 % 26], dtype=np.int16)),
        ("k2_plus_ene_675", np.array([int(c) for c in "385765770844675"], dtype=np.int16)),
        ("berlin_coord_52521340", np.array([int(c) for c in "52521340"], dtype=np.int16)),
        ("ene_675", np.array([6, 7, 5], dtype=np.int16)),
        ("compass_6_1125", np.array([6, 1, 1, 2, 5], dtype=np.int16)),
        ("pi_digits", np.array([int(c) for c in pi_100[:N]], dtype=np.int16)),
        ("phi_digits", np.array([int(c) for c in phi_100[:N]], dtype=np.int16)),
        ("e_digits", np.array([int(c) for c in e_100[:N]], dtype=np.int16)),
        ("primes_mod26", primes_mod26),
        ("primes_digits", np.array([int(c) for c in primes_digits], dtype=np.int16)),
        ("base5_clock", np.array([i % 5 for i in range(N)], dtype=np.int16)),
        ("hour24_mod26", np.array([i % 24 for i in range(N)], dtype=np.int16)),
    ]

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for tname, tperm in tlib:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            for sname, sarr in num_streams:
                m = len(sarr)
                max_rot = min(m, 24)
                for mult in (1, -1):  # +digit or -digit
                    for rot in range(max_rot):
                        k_full = (mult * sarr[(np.arange(N) + rot) % m]) % 26
                        kc = k_full[CRIB_POS]
                        for mode in MODES:
                            total_evals += 26
                            if mode == "vig":
                                diffs = (ct_c - pt_c - kc) % 26
                            elif mode == "beau":
                                diffs = (ct_c + pt_c - kc) % 26
                            else:
                                diffs = (pt_c - ct_c - kc) % 26
                            bc = np.bincount(diffs, minlength=26)
                            sh = int(np.argmax(bc))
                            hits = int(bc[sh])
                            if hits > best["matches"]:
                                ks = (k_full + sh) % 26
                                pt_arr = decrypt_array(ct_re, ks, mode)
                                pt_str = "".join(alpha[v] for v in pt_arr)
                                best = {
                                    "matches": hits,
                                    "ioc": round(index_of_coincidence(pt_str), 5),
                                    "ll": round(monogram_log_likelihood(pt_str), 4),
                                    "meta": f"{alpha_name}/{mode}/{tname}/{sname}/m={mult}/rot={rot}/sh={sh}",
                                    "sample": pt_str,
                                }

    return {
        "name": "Exp 14: K2 Coordinates / Compass / Pi / Phi / Primes Gronsfeld x Trans",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 15: Plaintext Moving-Sum & Generalized Lagged Affine Feedback (d=1..20)
# ---------------------------------------------------------------------------

def run_exp15() -> dict:
    """Test:
      15A) Plaintext moving-sum: C[i] = (a*P[i] + b*P[i+d] + K[i % p]) mod 26
           On crib pairs where BOTH i and i+d are inside cribs, we know exact P[i] and P[i+d]!
      15B) Generalized lagged affine ciphertext feedback:
           C[i] = (a*P[i] + b*C[i-d] + K[i % p]) mod 26  for d=1..20, invertible a in coprime(26), b in 1..25
    """
    t0 = time.perf_counter()
    total_evals = 0
    best_mov = {"matches": -1, "total_pairs": 0, "meta": ""}
    best_fb = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    coprimes = [a for a in range(1, 26) if a % 2 != 0 and a % 13 != 0]  # 12 invertible multipliers mod 26
    crib_set = set(int(p) for p in CRIB_POS)

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        pt_map = {int(p): int(v) for p, v in zip(CRIB_POS, PT_CRIB_NUM[alpha_name])}

        # 15A: Plaintext moving sum (d = 1..10, both + and -)
        for d in range(1, 11):
            valid_i = [i for i in sorted(crib_set) if (i + d) in crib_set]
            if len(valid_i) < 6:
                continue
            vi_arr = np.array(valid_i, dtype=np.int32)
            p_i = np.array([pt_map[i] for i in valid_i], dtype=np.int16)
            p_id = np.array([pt_map[i + d] for i in valid_i], dtype=np.int16)
            c_i = ct_all[vi_arr]
            for a in (1, 25):  # +1, -1
                for b in (1, 25):  # +1, -1
                    req_k = (c_i - a * p_i - b * p_id) % 26
                    for p in range(1, 7):
                        total_evals += 1
                        res = vi_arr % p
                        hits = 0
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                        if hits == len(valid_i) and len(valid_i) > best_mov["total_pairs"]:
                            best_mov = {
                                "matches": hits,
                                "total_pairs": len(valid_i),
                                "meta": f"{alpha_name}/d={d}/a={a}/b={b}/p={p}",
                            }
                        elif (hits, -p) > (best_mov["matches"], -99) and best_mov["matches"] < len(valid_i):
                            best_mov = {
                                "matches": hits,
                                "total_pairs": len(valid_i),
                                "meta": f"{alpha_name}/d={d}/a={a}/b={b}/p={p}",
                            }

        # 15B: Generalized lagged affine ciphertext feedback C[i] = (a*P[i] + b*C[i-d] + K[i%p]) mod 26
        pt_c = PT_CRIB_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        for d in range(1, 21):
            ct_lag = ct_all[(CRIB_POS - d) % N]
            for a in coprimes:
                ap = (a * pt_c) % 26
                for b in range(1, 26):
                    req_k = (ct_c - ap - b * ct_lag) % 26
                    for p in range(1, 9):
                        total_evals += 1
                        res = CRIB_POS % p
                        hits = 0
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                        if hits >= max(best_fb["matches"], 16):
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
                            if (hits, cv) > (best_fb["matches"], best_fb["cv"]):
                                inv_a = pow(a, -1, 26)
                                ct_lag_full = ct_all[(np.arange(N) - d) % N]
                                ks = key[np.arange(N) % p]
                                pt_arr = (inv_a * (ct_all - b * ct_lag_full - ks)) % 26
                                pt_str = "".join(alpha[v] for v in pt_arr)
                                best_fb = {
                                    "matches": hits,
                                    "cv": cv,
                                    "ioc": round(index_of_coincidence(pt_str), 5),
                                    "meta": f"{alpha_name}/d={d}/a={a}/b={b}/p={p}",
                                    "key": "".join(alpha[v] for v in key),
                                    "sample": pt_str,
                                }

    return {
        "name": "Exp 15: Plaintext Moving-Sum & Lagged Affine Feedback (d=1..20)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_moving_sum": best_mov,
        "best_feedback": best_fb,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp11, run_exp12, run_exp13, run_exp14, run_exp15):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 ROUND-3 EXPERIMENTS (EXP 11-15) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results3.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
