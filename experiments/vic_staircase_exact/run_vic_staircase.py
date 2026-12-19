#!/usr/bin/env python3
"""Exhaustive Exact Verification & K4 Scan for H17 VIC Staircase Transposition (w=7,8,9)
x Periodic Polyalphabetic Substitution (p=2..12, STD/KRYPTOS, Vig/Beau, Sub->Trans & Trans->Sub).

Sections:
  1. H17 prior-coverage overlap audit (exact unique permutations tested by H17 for w=7..9).
  2. Small-width (w=4, n=15 ragged, M=6 alphabet, p=2..3) exhaustive brute-force oracle
     verifying 100% exact set-equality with the slot-consistency solver across all 96,768
     concrete (perm, order, mode, key) pairs.
  3. Six 97-char blind synthetic positives (independent Python encryption, hiding col_order & key),
     covering w=7,8,9, inclusive=True/False, fwd/inv, Sub->Trans/Trans->Sub, STD/KRYPTOS, Vig/Beau,
     and ragged trailing cells; separately reporting true-config survival and 73-char unknown recovery.
  4. Real K4 exhaustive exact scan (w=7,8,9: 408,240 col orders x 2 boundaries x 2 dirs x 88 models
     = 143,700,480 exact evaluations) via vic_rs.exe with exact unique-map deduplication count.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.h17_intl_transpositions import gen_vic_disrupted, invert_perm, vic_disrupted_src

OUT_DIR = Path(__file__).resolve().parent
VIC_EXE = OUT_DIR / "vic_rs" / "target" / "release" / "vic_rs.exe"
OUT_JSON = OUT_DIR / "vic_staircase_results.json"

N_K4 = 97
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


# ===========================================================================
# 1. Independent Python Forward Encryption & Decryption (for Verification)
# ===========================================================================

def indep_vic_encrypt(
    pt: str,
    col_order: list[int],
    inclusive: bool,
    direction: str,
    order: str,
    alpha_str: str,
    mode: str,
    key_str: str,
) -> str:
    n = len(pt)
    m_size = len(alpha_str)
    a2i = {ch: i for i, ch in enumerate(alpha_str)}
    k_idx = [a2i[ch] for ch in key_str]
    p = len(k_idx)

    src = vic_disrupted_src(col_order, inclusive=inclusive, length=n)
    enc_gather = src if direction == "fwd" else invert_perm(src)

    def sub_enc(s: list[int]) -> list[int]:
        out = [0] * n
        for i, v in enumerate(s):
            kv = k_idx[i % p]
            out[i] = (v + kv) % m_size if mode == "Vig" else (kv - v) % m_size
        return out

    pt_idx = [a2i[ch] for ch in pt]
    if order == "Sub->Trans":
        mid = sub_enc(pt_idx)
        ct_idx = [mid[j] for j in enc_gather]
    elif order == "Trans->Sub":
        mid = [pt_idx[j] for j in enc_gather]
        ct_idx = sub_enc(mid)
    else:
        raise ValueError(order)
    return "".join(alpha_str[v] for v in ct_idx)


def indep_vic_decrypt(
    ct: str,
    col_order: list[int],
    inclusive: bool,
    direction: str,
    order: str,
    alpha_str: str,
    mode: str,
    key_slots: list[int],
) -> str:
    n = len(ct)
    m_size = len(alpha_str)
    a2i = {ch: i for i, ch in enumerate(alpha_str)}
    p = len(key_slots)

    src = vic_disrupted_src(col_order, inclusive=inclusive, length=n)
    sigma = invert_perm(src) if direction == "fwd" else src

    ct_idx = [a2i[ch] for ch in ct]
    out = ["?"] * n
    for i in range(n):
        j = sigma[i]
        slot = (i % p) if order == "Sub->Trans" else (j % p)
        kv = key_slots[slot]
        if kv < 0:
            out[i] = "?"
        else:
            cv = ct_idx[j]
            pv = (cv - kv) % m_size if mode == "Vig" else (kv - cv) % m_size
            out[i] = alpha_str[pv]
    return "".join(out)


# ===========================================================================
# 2. Small-Width (w=4, n=15, M=6) Exhaustive Brute-Force Oracle
# ===========================================================================

def run_small_oracle() -> dict[str, Any]:
    n = 15  # 15 % 4 = 3 ragged trailing cells!
    w = 4
    alpha6 = "ABCDEF"
    m_size = 6
    a2i = {c: i for i, c in enumerate(alpha6)}
    pt_true = "ABECDFABDCFEABC"
    crib_pos = [0, 2, 4, 6, 8, 10, 12, 14]
    cribs = {p: pt_true[p] for p in crib_pos}

    # Plant a known cipher with w=4, inclusive=False, dir=inv, Trans->Sub, Beau, p=3
    ct = indep_vic_encrypt(pt_true, [2, 0, 3, 1], False, "inv", "Trans->Sub", alpha6, "Beau", "DFE")

    bf_consistent: set[tuple] = set()
    slot_consistent: set[tuple] = set()
    total_bf = 0

    for ord_t in itertools.permutations(range(w)):
        ord_l = list(ord_t)
        for incl in (True, False):
            src = vic_disrupted_src(ord_l, inclusive=incl, length=n)
            inv = invert_perm(src)
            for direction, sigma in (("fwd", inv), ("inv", src)):
                for order in ("Sub->Trans", "Trans->Sub"):
                    for mode in ("Vig", "Beau"):
                        for p in (2, 3):
                            # 1) Slot-consistency check
                            slots = [-1] * p
                            ok_slot = True
                            for pos, ch in cribs.items():
                                j = sigma[pos]
                                s = (pos % p) if order == "Sub->Trans" else (j % p)
                                cv, pv = a2i[ct[j]], a2i[ch]
                                req = (cv - pv) % m_size if mode == "Vig" else (cv + pv) % m_size
                                if slots[s] == -1:
                                    slots[s] = req
                                elif slots[s] != req:
                                    ok_slot = False
                                    break
                            if ok_slot:
                                # Expand any free slots for exact set comparison with brute-force
                                ranges = [[v] if v >= 0 else list(range(m_size)) for v in slots]
                                for kt in itertools.product(*ranges):
                                    slot_consistent.add((ord_t, incl, direction, order, mode, p, kt))

                            # 2) Independent exhaustive brute-force over all 6^p keys
                            for kt in itertools.product(range(m_size), repeat=p):
                                total_bf += 1
                                pt_dec = indep_vic_decrypt(ct, ord_l, incl, direction, order, alpha6, mode, list(kt))
                                if all(pt_dec[pos] == ch for pos, ch in cribs.items()):
                                    bf_consistent.add((ord_t, incl, direction, order, mode, p, kt))

    assert slot_consistent == bf_consistent, f"Oracle mismatch: {len(slot_consistent)} vs {len(bf_consistent)}"
    true_tuple = ((2, 0, 3, 1), False, "inv", "Trans->Sub", "Beau", 3, (3, 5, 4))
    assert true_tuple in bf_consistent
    return {
        "n": n, "w": w, "m_size": m_size, "periods": [2, 3],
        "total_bruteforce_checks": total_bf,
        "bf_hits": len(bf_consistent),
        "slot_hits": len(slot_consistent),
        "exact_set_equality": True,
        "true_key_in_hits": True,
    }


# ===========================================================================
# 3. Audit H17 Prior Coverage for w=7..9
# ===========================================================================

def audit_h17_overlap() -> dict[int, int]:
    by_w: dict[int, set[tuple[int, ...]]] = {7: set(), 8: set(), 9: set()}
    for desc, sigma in gen_vic_disrupted():
        for w in (7, 8, 9):
            if desc.startswith(f"vic_w{w}("):
                by_w[w].add(tuple(sigma))
    return {w: len(s) for w, s in by_w.items()}


# ===========================================================================
# 4. Six 97-Char Blind Synthetic Positives (w=7,8,9; both boundaries, orders, dirs)
# ===========================================================================

def run_vic_rs(ct: str, min_w: int = 7, max_w: int = 9, count_unique: bool = False, threads: int = 6) -> dict[str, Any]:
    cmd = [
        str(VIC_EXE), "--ct", ct, "--min-w", str(min_w), "--max-w", str(max_w), "--threads", str(threads)
    ]
    if count_unique:
        cmd.append("--count-unique")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def run_synthetic_positives() -> list[dict[str, Any]]:
    pt = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHANNE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(pt) == N_K4
    unk_pos = [i for i in range(N_K4) if i not in CRIB_CHARS]

    specs = [
        ("syn1_w7_inc_fwd_SubTrans_KRY_Vig_p6",  [3, 0, 5, 1, 6, 2, 4],       True,  "fwd", "Sub->Trans", "KRYPTOS", "Vig",  "SHADOW"),
        ("syn2_w7_exc_inv_TransSub_STD_Beau_p8", [6, 2, 0, 4, 1, 5, 3],       False, "inv", "Trans->Sub", "STD",     "Beau", "ABSCISSA"),
        ("syn3_w8_inc_inv_SubTrans_STD_Vig_p7",  [5, 1, 7, 0, 3, 6, 2, 4],    True,  "inv", "Sub->Trans", "STD",     "Vig",  "KRYPTOS"),
        ("syn4_w8_exc_fwd_TransSub_KRY_Beau_p9", [2, 7, 4, 0, 5, 1, 6, 3],    False, "fwd", "Trans->Sub", "KRYPTOS", "Beau", "LABYRINTH"),
        ("syn5_w9_inc_fwd_TransSub_STD_Vig_p10", [8, 3, 0, 6, 2, 7, 1, 5, 4], True,  "fwd", "Trans->Sub", "STD",     "Vig",  "PALIMPSEST"),
        ("syn6_w9_exc_inv_SubTrans_KRY_Beau_p5", [4, 8, 1, 6, 0, 3, 7, 2, 5], False, "inv", "Sub->Trans", "KRYPTOS", "Beau", "CLOCK"),
    ]

    results = []
    for name, col_ord, incl, direction, order, aname, mode, key_str in specs:
        w = len(col_ord)
        alpha = ALPHABETS[aname]
        ct = indep_vic_encrypt(pt, col_ord, incl, direction, order, alpha, mode, key_str)
        # Run vic_rs blindly across ALL 7! + 8! + 9! column orders (no hint given!)
        res = run_vic_rs(ct, min_w=7, max_w=9, count_unique=False, threads=6)

        a2i = {c: i for i, c in enumerate(alpha)}
        true_k_idx = [a2i[c] for c in key_str]

        matched = None
        for h in res["hits"]:
            if (
                h["width"] == w
                and h["col_order"] == col_ord
                and h["inclusive"] == incl
                and h["dir"] == direction
                and h["order"] == order
                and h["alpha"] == aname
                and h["mode"] == mode
                and h["period"] == len(key_str)
            ):
                matched = h
                break
        assert matched is not None, f"Synthetic positive {name} NOT recovered by vic_rs!"
        # Verify all occupied key slots match true key
        for kv_got, kv_true in zip(matched["key_slots"], true_k_idx):
            if kv_got >= 0:
                assert kv_got == kv_true, f"Key slot mismatch in {name}!"

        pt_dec = indep_vic_decrypt(ct, col_ord, incl, direction, order, alpha, mode, matched["key_slots"])
        unk_read_exact = sum(1 for i in unk_pos if pt_dec[i] == pt[i])
        unk_determined = sum(1 for i in unk_pos if pt_dec[i] != "?")
        assert unk_read_exact == unk_determined
        # Check 97/97 re-encryption if all slots occupied
        reenc_ok = False
        if all(v >= 0 for v in matched["key_slots"]):
            rec_key = "".join(alpha[v] for v in matched["key_slots"])
            reenc_ok = (indep_vic_encrypt(pt_dec, col_ord, incl, direction, order, alpha, mode, rec_key) == ct)
            assert reenc_ok

        results.append({
            "name": name,
            "width": w,
            "ragged_rem": N_K4 % w,
            "inclusive": incl,
            "dir": direction,
            "order": order,
            "alpha": aname,
            "mode": mode,
            "period": len(key_str),
            "total_hits_across_w7_9": res["total_hits"],
            "true_config_survived": True,
            "unknown_73_read_exact": unk_read_exact,
            "reenc_97_ok": reenc_ok,
            "elapsed_s": res["elapsed_s"],
        })
    return results


# ===========================================================================
# 5. Main
# ===========================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/4] H17 Prior-Coverage Overlap Audit (w=7..9) ===", flush=True)
    h17_cov = audit_h17_overlap()
    print(f"  H17 unique VIC disrupted maps tested: {h17_cov}", flush=True)

    print("\n=== [2/4] Small-Width Exhaustive Brute-Force Oracle (w=4, n=15, M=6, 96,768 checks) ===", flush=True)
    oracle_res = run_small_oracle()
    print(f"  Oracle: {oracle_res}", flush=True)

    print("\n=== [3/4] Six 97-Char Blind Synthetic Positives (w=7..9, both boundaries/orders/dirs) ===", flush=True)
    syn_res = run_synthetic_positives()
    for s in syn_res:
        print(
            f"  {s['name']}: survived={s['true_config_survived']} total_hits={s['total_hits_across_w7_9']} "
            f"unk73={s['unknown_73_read_exact']}/73 reenc97={s['reenc_97_ok']} ({s['elapsed_s']}s)",
            flush=True,
        )

    print("\n=== [4/4] Real K4 Exhaustive Exact Scan (w=7,8,9: 143,700,480 evaluations + unique map count) ===", flush=True)
    k4_res = run_vic_rs(K4_CIPHERTEXT, min_w=7, max_w=9, count_unique=True, threads=6)
    for pw in k4_res["per_width"]:
        print(
            f"  w={pw['width']}: col_orders={pw['col_orders']:,}, raw_maps={pw['raw_maps']:,}, "
            f"unique_maps={pw['unique_maps']:,}, raw_evals={pw['raw_evals']:,}, "
            f"hits={pw['hits']}, elapsed={pw['elapsed_s']}s",
            flush=True,
        )
    print(
        f"  TOTAL Real K4: global_unique_maps={k4_res['global_unique_maps']:,}, "
        f"total_hits={k4_res['total_hits']}, elapsed={k4_res['elapsed_s']}s",
        flush=True,
    )

    out = {
        "h17_prior_unique_maps_w7_9": h17_cov,
        "small_oracle_w4_n15_M6": oracle_res,
        "synthetic_97char_positives": syn_res,
        "real_k4_exhaustive_w7_9": k4_res,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. Wrote {OUT_JSON.name} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
