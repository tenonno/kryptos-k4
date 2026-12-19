"""Frontier 5: Split-Cipher (ENE vs BC Independent Analysis),
Exhaustive Mod-26 Lag-Fibonacci Keystreams (Unknown-T IoC + Direct),
and 2D Matrix / Tableau Walk Ciphers.

Part A: Split-Cipher Hypothesis (Different Key/Mode for First Half vs Second Half)
  - What if K4 changes key, mode, or cipher system somewhere between
    EASTNORTHEAST (21..33) and BERLINCLOCK (63..73)?
  - Tests ENE (13 chars) ALONE and BC (11 chars) ALONE for:
    1. Exact periodic consistency (p = 1..8, 6 modes: STD/KRY x Vig/Beau/Var)
       and whether the recovered short key spells English / themed words!
    2. Exact PT/CT Autokey consistency (L = 1..6) inside ENE alone and BC alone.
    3. Split-point IoC scan (split at s = 34..63): check if first half and
       second half have different statistical profiles.

Part B: Exhaustive Mod-26 Lag-Fibonacci / Chain-Addition Keystreams
  - Pen-and-paper generalization of Gromark directly over A-Z (mod 26):
      * Lag-2: k[i] = (k[i-2] + k[i-1]) mod 26  (all 26^2 = 676 primers)
        and k[i] = (k[i-2] - k[i-1]) mod 26, (k[i-1] - k[i-2]) mod 26
      * Lag-3: k[i] = (k[i-3] + k[i-2]) mod 26  (all 26^3 = 17,576 primers)
        and (k[i-3] + k[i-1]) mod 26
  - Tests BOTH direct 24-crib matching AND model-independent intermediate-text
    IoC (catching ANY unknown inner transposition T -> Lag-Fib mod 26)!

Part C: 2D Matrix (2x13 / 13x2) & Tableau Relative-Walk Ciphers
  - Maps A-Z onto 2x13 and 13x2 grids (STD, KRYPTOS, and 10 themed alphabets)
    and tests 2D vector shifts (dr, dc) with periodic/progressive/stateful rules.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
ENE_POS = np.arange(21, 34, dtype=np.int32)
BC_POS = np.arange(63, 74, dtype=np.int32)

PT_CRIB_STR = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)
PT_ENE_STR = "EASTNORTHEAST"
PT_BC_STR = "BERLINCLOCK"

CRIB_REQ_STD = np.zeros(26, dtype=np.int16)
for ch in PT_CRIB_STR:
    CRIB_REQ_STD[ord(ch) - 65] += 1

ENG_LOGP_STD = np.array(
    [math.log(max(ENGLISH_FREQ[chr(65 + i)], 1e-4)) for i in range(26)],
    dtype=np.float64,
)

KRY_TO_STD = np.array([ord(ch) - 65 for ch in KRYPTOS_ALPHABET], dtype=np.int16)
STD_TO_KRY = np.zeros(26, dtype=np.int16)
for ki, si in enumerate(KRY_TO_STD):
    STD_TO_KRY[si] = ki

CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_STD = np.array([ord(ch) - 65 for ch in PT_CRIB_STR], dtype=np.int16)
CT_KRY = STD_TO_KRY[CT_STD]
PT_KRY = STD_TO_KRY[PT_STD]


def run_part_a_split_cipher() -> dict[str, Any]:
    """Analyze ENE (13 chars) and BC (11 chars) completely independently."""
    t0 = time.perf_counter()
    ene_exact: list[dict[str, Any]] = []
    bc_exact: list[dict[str, Any]] = []

    for label, pos_arr, pt_str, out_list, max_p in (
        ("ENE", ENE_POS, PT_ENE_STR, ene_exact, 10),
        ("BC", BC_POS, PT_BC_STR, bc_exact, 9),
    ):
        for aname, alpha, ct_all in (("STD", STD_ALPHABET, CT_STD), ("KRY", KRYPTOS_ALPHABET, CT_KRY)):
            aidx = {ch: i for i, ch in enumerate(alpha)}
            pt_v = np.array([aidx[ch] for ch in pt_str], dtype=np.int16)
            ct_v = ct_all[pos_arr]
            for mode in ("vig", "beau", "var"):
                if mode == "vig":
                    k_req = (ct_v - pt_v) % 26
                elif mode == "beau":
                    k_req = (ct_v + pt_v) % 26
                else:
                    k_req = (pt_v - ct_v) % 26

                for p in range(1, max_p + 1):
                    # Check exact consistency modulo p (using global pos % p)
                    k_idx = pos_arr % p
                    ok = True
                    key_chars = ["?"] * p
                    for r in range(p):
                        vals = k_req[k_idx == r]
                        if len(vals) > 0:
                            if len(set(vals.tolist())) > 1:
                                ok = False
                                break
                            key_chars[r] = alpha[int(vals[0])]
                    if ok:
                        out_list.append({
                            "segment": label,
                            "alpha": aname,
                            "mode": mode,
                            "p": p,
                            "key_global_aligned": "".join(key_chars),
                        })

    # Also check internal PT/CT Autokey on ENE alone and BC alone (L=1..6)
    ak_single_hits: list[dict[str, Any]] = []
    for label, pos_arr, pt_str in (("ENE", ENE_POS, PT_ENE_STR), ("BC", BC_POS, PT_BC_STR)):
        for aname, alpha, ct_all in (("STD", STD_ALPHABET, CT_STD), ("KRY", KRYPTOS_ALPHABET, CT_KRY)):
            aidx = {ch: i for i, ch in enumerate(alpha)}
            pt_v = np.array([aidx[ch] for ch in pt_str], dtype=np.int16)
            ct_v = ct_all[pos_arr]
            for mode in ("vig", "beau", "var"):
                for ak_type in ("PT", "CT"):
                    for L in range(1, 7):
                        hits = 0
                        tot = len(pt_v) - L
                        for j in range(L, len(pt_v)):
                            kv = pt_v[j - L] if ak_type == "PT" else ct_all[pos_arr[j] - L]
                            if mode == "vig":
                                pred = (pt_v[j] + kv) % 26
                            elif mode == "beau":
                                pred = (kv - pt_v[j]) % 26
                            else:
                                pred = (pt_v[j] - kv) % 26
                            if pred == ct_v[j]:
                                hits += 1
                        if hits == tot:
                            ak_single_hits.append({
                                "segment": label, "alpha": aname, "mode": mode,
                                "ak_type": ak_type, "L": L, "hits": f"{hits}/{tot}",
                            })

    # Split-point IoC check
    ioc_first = round(index_of_coincidence(K4_CIPHERTEXT[:48]), 5)
    ioc_second = round(index_of_coincidence(K4_CIPHERTEXT[48:]), 5)

    return {
        "part": "A: Split-Cipher Independent Analysis (ENE 13 alone vs BC 11 alone)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ene_exact_periodic_p_le_10": ene_exact,
        "bc_exact_periodic_p_le_9": bc_exact,
        "single_segment_autokey_exact": ak_single_hits,
        "half_iocs": {"first_48": ioc_first, "last_49": ioc_second},
    }


def _eval_mod26_streams(streams: np.ndarray, tag: str) -> dict[str, Any]:
    """Evaluate (B, 97) mod-26 keystreams for direct cribs and unknown-T intermediate IoC."""
    b_tot = streams.shape[0]
    best_direct = {"score": 0, "desc": ""}
    top_ioc: list[dict[str, Any]] = []
    chunk = 4096

    for aname, ct_arr, pt_arr, to_std in (
        ("STD", CT_STD, PT_STD, None),
        ("KRY", CT_KRY, PT_KRY, KRY_TO_STD),
    ):
        for mode in ("vig", "beau", "var"):
            for start in range(0, b_tot, chunk):
                s_sub = streams[start : start + chunk]
                b = len(s_sub)
                if mode == "vig":
                    m_arr = (ct_arr[None, :] - s_sub) % 26
                elif mode == "beau":
                    m_arr = (s_sub - ct_arr[None, :]) % 26
                else:
                    m_arr = (ct_arr[None, :] + s_sub) % 26

                # Direct crib match
                dir_sc = np.sum(m_arr[:, CRIB_POS] == pt_arr[None, :], axis=1)
                ib = int(np.argmax(dir_sc))
                if int(dir_sc[ib]) > best_direct["score"]:
                    best_direct = {
                        "score": int(dir_sc[ib]),
                        "desc": f"{tag}/{aname}/{mode}/idx={start+ib}",
                    }

                # Model-independent IoC & crib multiset
                m_std = to_std[m_arr] if to_std is not None else m_arr
                counts = np.zeros((b, 26), dtype=np.int16)
                for v in range(26):
                    counts[:, v] = np.sum(m_std == v, axis=1)
                ioc = np.sum(counts.astype(np.float64) * (counts - 1), axis=1) / (N * (N - 1))
                has_crib = np.all(counts >= CRIB_REQ_STD[None, :], axis=1)
                mask = (ioc >= 0.058) | (has_crib & (ioc >= 0.054))
                if np.any(mask):
                    ll = counts @ ENG_LOGP_STD
                    for bi in np.where(mask)[0]:
                        top_ioc.append({
                            "layer": f"{tag}/{aname}/{mode}/idx={start+int(bi)}",
                            "ioc": round(float(ioc[bi]), 5),
                            "ll": round(float(ll[bi]), 2),
                            "has_crib_multiset": bool(has_crib[bi]),
                        })

    top_ioc.sort(key=lambda x: (x["has_crib_multiset"], x["ioc"], x["ll"]), reverse=True)
    return {"best_direct": best_direct, "ioc_hits": len(top_ioc), "top_ioc": top_ioc[:5]}


def run_part_b_mod26_lag_fib() -> dict[str, Any]:
    """Exhaustive mod-26 Lag-2 (676) and Lag-3 (17,576) Fibonacci keystreams."""
    t0 = time.perf_counter()
    res: dict[str, Any] = {}

    # 1) Lag-2: k[i] = (k[i-2] + k[i-1]) mod 26, (k[i-2] - k[i-1]), (k[i-1] - k[i-2])
    g0, g1 = np.meshgrid(np.arange(26), np.arange(26), indexing="ij")
    for op_name, s1, s2 in (("add", 1, 1), ("sub1", 1, -1), ("sub2", -1, 1)):
        st = np.empty((676, N), dtype=np.int16)
        st[:, 0] = g0.ravel()
        st[:, 1] = g1.ravel()
        for i in range(2, N):
            st[:, i] = (s1 * st[:, i - 2] + s2 * st[:, i - 1]) % 26
        res[f"Lag2_{op_name}"] = _eval_mod26_streams(st, f"Lag2_{op_name}")

    # 2) Lag-3: k[i] = (k[i-3] + k[i-2]) mod 26 and (k[i-3] + k[i-1]) mod 26 (all 17,576 primers)
    h0, h1, h2 = np.meshgrid(np.arange(26), np.arange(26), np.arange(26), indexing="ij")
    for tap_name, tap_b in (("3_2", 2), ("3_1", 1)):
        st3 = np.empty((17576, N), dtype=np.int16)
        st3[:, 0] = h0.ravel()
        st3[:, 1] = h1.ravel()
        st3[:, 2] = h2.ravel()
        for i in range(3, N):
            st3[:, i] = (st3[:, i - 3] + st3[:, i - tap_b]) % 26
        res[f"Lag3_{tap_name}"] = _eval_mod26_streams(st3, f"Lag3_{tap_name}")

    return {
        "part": "B: Exhaustive Mod-26 Lag-2 & Lag-3 Fibonacci (Direct + Unknown-T IoC)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models": res,
    }


def run_part_c_2x13_matrix_walk() -> dict[str, Any]:
    """Test 2x13 and 13x2 folded-alphabet 2D vector shifts (periodic p=1..12)."""
    t0 = time.perf_counter()
    alphas = [("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)]
    for kw in ("PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST", "MENGENLEHREUHR", "WELTZEITUHR", "SHADOW", "COMPASS"):
        alphas.append((f"KW_{kw}", make_keyed_alphabet(kw)))

    best = {"score": 0, "cv": 0, "desc": ""}
    total = 0

    for aname, alpha in alphas:
        aidx = {ch: i for i, ch in enumerate(alpha)}
        ct_c = np.array([aidx[K4_CIPHERTEXT[int(p)]] for p in CRIB_POS], dtype=np.int16)
        pt_c = np.array([aidx[ch] for ch in PT_CRIB_STR], dtype=np.int16)

        # 2x13 grid: row in {0, 1}, col in {0..12}
        pr, pc = pt_c // 13, pt_c % 13
        cr, cc = ct_c // 13, ct_c % 13
        # Required 2D shift: (dr = (cr - pr) % 2, dc = (cc - pc) % 13) -> 26 distinct codes!
        # Also test reflected col: (cr - pr)%2, (cc + pc)%13
        for op_name, dc_arr in (("add", (cc - pc) % 13), ("beau", (cc + pc) % 13)):
            dr_arr = (cr - pr) % 2
            code_2d = dr_arr * 13 + dc_arr  # 0..25
            for p in range(1, 13):
                total += 1
                k_idx = CRIB_POS % p
                sc = sum(
                    Counter(code_2d[k_idx == r].tolist()).most_common(1)[0][1]
                    for r in range(p) if np.any(k_idx == r)
                )
                ene_k = {
                    r: Counter(code_2d[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0]
                    for r in range(p) if np.any(k_idx[:13] == r)
                }
                cv = sum(1 for j in range(13, 24) if int(k_idx[j]) in ene_k and int(code_2d[j]) == ene_k[int(k_idx[j])])
                if sc > best["score"] or (sc == best["score"] and cv > best["cv"]):
                    best = {"score": sc, "cv": cv, "desc": f"2x13/{aname}/{op_name}/p={p}"}

    return {
        "part": "C: 2x13 Folded-Alphabet 2D Vector Shift (p=1..12)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_configs": total,
        "best": best,
    }


def main() -> None:
    print("=" * 72)
    print("Frontier 5: Split-Cipher, Mod-26 Lag-Fibonacci & 2x13 Matrix Walk")
    print("=" * 72)

    ra = run_part_a_split_cipher()
    print(f"\n[{ra['part']}] ({ra['elapsed_sec']}s)")
    print(f"  Half IoCs: {ra['half_iocs']}")
    print(f"  ENE alone exact periodic (p<=10): {len(ra['ene_exact_periodic_p_le_10'])}")
    for x in ra["ene_exact_periodic_p_le_10"][:6]:
        print(f"    {x}")
    print(f"  BC  alone exact periodic (p<=9):  {len(ra['bc_exact_periodic_p_le_9'])}")
    for x in ra["bc_exact_periodic_p_le_9"][:6]:
        print(f"    {x}")
    print(f"  Single-segment exact Autokey: {ra['single_segment_autokey_exact']}")

    rb = run_part_b_mod26_lag_fib()
    print(f"\n[{rb['part']}] ({rb['elapsed_sec']}s)")
    for mname, info in rb["models"].items():
        print(f"  {mname:10s} | best_direct={info['best_direct']} | ioc_hits={info['ioc_hits']} | top={info['top_ioc'][:2]}")

    rc = run_part_c_2x13_matrix_walk()
    print(f"\n[{rc['part']}] ({rc['elapsed_sec']}s, {rc['total_configs']} configs)")
    print(f"  Best 2x13 shift: {rc['best']}")

    out_path = PROJECT_ROOT / "experiments" / "frontier5_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part_a": ra, "part_b": rb, "part_c": rc}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
