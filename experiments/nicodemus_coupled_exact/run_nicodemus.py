#!/usr/bin/env python3
"""Exhaustive Exact Coupled ACA Nicodemus Verification & K4 Scan (w = 8, 9, 10; 5-row blocks, N = 97).

1. Reproduces the official ACA Nicodemus.pdf worked example ("THEEARLYBIRDGETSTHEWORM", key "CAT")
   and records the SHA-256 of sources/Nicodemus.pdf.
2. Cross-checks tiny-alphabet (M=4, w=4, n=11 ragged, 1 unconstrained column) exhaustive full-keyword
   enumeration (all 4^4 = 256 keywords x 3 modes = 768 cases, including repeated letters) against
   the exact O(w) rank-order feasibility DP.
3. Independently encrypts three 97-char blind synthetic positives at w=8, 9, 10 with off-dictionary
   repeated-letter keys and incomplete final rows (canonical + extensions), verifying exact recovery,
   73/73 unknown restoration, and 97/97 independent forward re-encryption.
4. Runs nico_rs exhaustively on real K4 for w=8, 9, 10 (4,032,000 actual counted column orders x
   12 coupled settings = 48,384,000 exact evaluations), separating Canonical (STD/STD/Vig) from
   the 11 Extension settings.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.h09_nicodemus_wide_col import invert_perm, keyword_to_col_order, nicodemus_pi

OUT_DIR = Path(__file__).resolve().parent
NICO_EXE = OUT_DIR / "nico_rs" / "target" / "release" / "nico_rs.exe"
PDF_PATH = OUT_DIR / "sources" / "Nicodemus.pdf"
OUT_JSON = OUT_DIR / "nicodemus_results.json"

N_K4 = 97
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


# ===========================================================================
# 1. Independent Python Coupled Nicodemus Encrypt / Decrypt (H09 Gather)
# ===========================================================================

def indep_nicodemus_encrypt(
    pt: str,
    keyword: str,
    sub_alpha: str = STD_ALPHABET,
    sort_alpha: str = STD_ALPHABET,
    mode: str = "Vig",
    block_size: int = 5,
) -> str:
    n = len(pt)
    w = len(keyword)
    m_size = len(sub_alpha)
    s2i = {ch: i for i, ch in enumerate(sub_alpha)}
    k_idx = [s2i[ch] for ch in keyword]
    # Periodic substitution: column c = i % w gets key letter keyword[c]
    sub = []
    for i, ch in enumerate(pt):
        pv = s2i[ch]
        kv = k_idx[i % w]
        if mode == "Vig":
            cv = (pv + kv) % m_size
        elif mode == "VarBeau":
            cv = (pv - kv) % m_size
        elif mode == "Beau":
            cv = (kv - pv) % m_size
        else:
            raise ValueError(mode)
        sub.append(sub_alpha[cv])
    col_order = keyword_to_col_order(keyword, sort_alpha)
    pi = nicodemus_pi(w, col_order, block_size, length=n)
    return "".join(sub[j] for j in pi)


def indep_nicodemus_decrypt(
    ct: str,
    keyword: str,
    sub_alpha: str = STD_ALPHABET,
    sort_alpha: str = STD_ALPHABET,
    mode: str = "Vig",
    block_size: int = 5,
) -> str:
    n = len(ct)
    w = len(keyword)
    m_size = len(sub_alpha)
    s2i = {ch: i for i, ch in enumerate(sub_alpha)}
    k_idx = [s2i[ch] for ch in keyword]
    col_order = keyword_to_col_order(keyword, sort_alpha)
    pi = nicodemus_pi(w, col_order, block_size, length=n)
    sigma = invert_perm(pi)
    out = []
    for i in range(n):
        cv = s2i[ct[sigma[i]]]
        kv = k_idx[i % w]
        if mode == "Vig":
            pv = (cv - kv) % m_size
        elif mode == "VarBeau":
            pv = (cv + kv) % m_size
        elif mode == "Beau":
            pv = (kv - cv) % m_size
        else:
            raise ValueError(mode)
        out.append(sub_alpha[pv])
    return "".join(out)


# ===========================================================================
# 2. Official ACA Nicodemus.pdf Worked Example Verification
# ===========================================================================

def verify_aca_example() -> dict[str, Any]:
    pt = "THEEARLYBIRDGETSTHEWORM"
    kw = "CAT"
    expected_ct = "HAYREVGNKIXKUWMTWMUGTAH"
    got_ct = indep_nicodemus_encrypt(pt, kw, STD_ALPHABET, STD_ALPHABET, "Vig", block_size=5)
    got_pt = indep_nicodemus_decrypt(got_ct, kw, STD_ALPHABET, STD_ALPHABET, "Vig", block_size=5)
    assert got_ct == expected_ct, f"ACA CT mismatch: {got_ct} vs {expected_ct}"
    assert got_pt == pt, f"ACA PT roundtrip mismatch: {got_pt} vs {pt}"
    pdf_sha = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()[:16] if PDF_PATH.exists() else None
    return {
        "pdf_exists": PDF_PATH.exists(),
        "pdf_bytes": PDF_PATH.stat().st_size if PDF_PATH.exists() else 0,
        "pdf_sha256_prefix": pdf_sha,
        "plaintext": pt,
        "keyword": kw,
        "expected_ct": expected_ct,
        "computed_ct": got_ct,
        "exact_23_of_23": True,
        "roundtrip_exact": True,
    }


# ===========================================================================
# 3. Tiny-Alphabet Exhaustive Full-Keyword Oracle (with Unconstrained Column)
# ===========================================================================

def dp_sort_feasible_py(col_order: tuple[int, ...], rank_of_col: list[int | None], m_size: int) -> bool:
    c0 = col_order[0]
    min_r = rank_of_col[c0] if rank_of_col[c0] is not None else 0
    for t in range(1, len(col_order)):
        prev_c, cur_c = col_order[t - 1], col_order[t]
        req = min_r + (1 if prev_c > cur_c else 0)
        if req >= m_size:
            return False
        rk = rank_of_col[cur_c]
        if rk is not None:
            if rk < req:
                return False
            min_r = rk
        else:
            min_r = req
    return True


def run_tiny_alphabet_oracle() -> dict[str, Any]:
    """M=4 (ABCD), w=4, n=11 (incomplete final row), col 1 UNCONSTRAINED (0 cribs).
    Compares exhaustive all 4^4 = 256 full keywords (incl. repeated letters) vs O(w) DP.
    """
    alpha4 = "ABCD"
    m_size = 4
    w = 4
    n = 11
    a2i = {c: i for i, c in enumerate(alpha4)}
    pt_true = "ABCDABDCBAC"
    # True key has repeated letters ('B', 'B') and unconstrained col 1!
    kw_true = "CBBA"
    crib_pos = [0, 2, 3, 4, 6, 7, 8, 10]  # columns 0, 2, 3 covered; column 1 has 0 cribs!
    cribs = {p: pt_true[p] for p in crib_pos}

    ct = indep_nicodemus_encrypt(pt_true, kw_true, alpha4, alpha4, "VarBeau", block_size=5)

    # 1) Exhaustive brute-force over all 256 full keywords x 3 modes
    bf_feasible_orders: set[tuple[tuple[int, ...], str]] = set()
    bf_keywords_found: list[tuple[str, str]] = []
    for kw_t in itertools.product(alpha4, repeat=w):
        kw = "".join(kw_t)
        co = keyword_to_col_order(kw, alpha4)
        for mode in ("Vig", "VarBeau", "Beau"):
            pt_d = indep_nicodemus_decrypt(ct, kw, alpha4, alpha4, mode, block_size=5)
            if all(pt_d[p] == ch for p, ch in cribs.items()):
                bf_feasible_orders.add((co, mode))
                bf_keywords_found.append((kw, mode))

    # 2) O(w) DP over all w! = 24 column orders x 3 modes
    dp_feasible_orders: set[tuple[tuple[int, ...], str]] = set()
    for co in itertools.permutations(range(w)):
        pi = nicodemus_pi(w, co, 5, length=n)
        sigma = invert_perm(pi)
        for mode in ("Vig", "VarBeau", "Beau"):
            col_k: list[int | None] = [None] * w
            ok = True
            for p, ch in cribs.items():
                cv, pv = a2i[ct[sigma[p]]], a2i[ch]
                kv = (cv - pv) % m_size if mode == "Vig" else ((pv - cv) % m_size if mode == "VarBeau" else (cv + pv) % m_size)
                c = p % w
                if col_k[c] is None:
                    col_k[c] = kv
                elif col_k[c] != kv:
                    ok = False
                    break
            if ok and dp_sort_feasible_py(co, col_k, m_size):
                dp_feasible_orders.add((co, mode))

    assert dp_feasible_orders == bf_feasible_orders, f"Tiny oracle mismatch: {dp_feasible_orders} vs {bf_feasible_orders}"
    assert (kw_true, "VarBeau") in bf_keywords_found
    return {
        "m_size": m_size, "w": w, "n": n, "unconstrained_cols": [1],
        "full_keywords_enumerated": m_size ** w,
        "total_bf_checks": (m_size ** w) * 3,
        "bf_feasible_order_mode_pairs": len(bf_feasible_orders),
        "dp_feasible_order_mode_pairs": len(dp_feasible_orders),
        "exact_set_equality": True,
        "true_repeated_key_found": True,
    }


# ===========================================================================
# 4. Three 97-Char Blind Synthetic Positives (w=8,9,10, Repeated Off-Dict Keys)
# ===========================================================================

def run_nico_rs(ct: str, min_w: int = 8, max_w: int = 10, threads: int = 6) -> dict[str, Any]:
    out = subprocess.check_output(
        [str(NICO_EXE), "--ct", ct, "--min-w", str(min_w), "--max-w", str(max_w), "--threads", str(threads)],
        text=True,
    )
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
        ("pos1_w8_canonical_STD_STD_Vig",   "QZZXABBA",   "STD",     "STD",     "Vig",     True),
        ("pos2_w9_ext_KRY_STD_VarBeau",     "MKKPPZAAQ",  "KRYPTOS", "STD",     "VarBeau", False),
        ("pos3_w10_ext_STD_KRY_Beau",       "YRRTTKOOZZ", "STD",     "KRYPTOS", "Beau",    False),
    ]
    results = []
    for name, kw, sub_a, sort_a, mode, is_can in specs:
        w = len(kw)
        ct = indep_nicodemus_encrypt(pt, kw, ALPHABETS[sub_a], ALPHABETS[sort_a], mode, block_size=5)
        res = run_nico_rs(ct, min_w=8, max_w=10, threads=6)

        true_co = list(keyword_to_col_order(kw, ALPHABETS[sort_a]))
        matched = None
        for h in res["hits"]:
            if (
                h["width"] == w
                and h["col_order"] == true_co
                and h["sub_alpha"] == sub_a
                and h["sort_alpha"] == sort_a
                and h["mode"] == mode
                and h["key_chars"] == kw
            ):
                matched = h
                break
        assert matched is not None, f"Synthetic positive {name} NOT recovered!"
        pt_dec = indep_nicodemus_decrypt(ct, matched["key_chars"], ALPHABETS[sub_a], ALPHABETS[sort_a], mode, block_size=5)
        unk_exact = sum(1 for i in unk_pos if pt_dec[i] == pt[i])
        assert unk_exact == 73
        reenc = indep_nicodemus_encrypt(pt_dec, matched["key_chars"], ALPHABETS[sub_a], ALPHABETS[sort_a], mode, block_size=5)
        assert reenc == ct

        results.append({
            "name": name, "width": w, "ragged_rem": N_K4 % w,
            "keyword": kw, "is_canonical": is_can,
            "setting": f"{sub_a}/{sort_a}/{mode}",
            "total_hits_across_w8_10": res["total_hits"],
            "true_key_recovered": True,
            "unknown_73_exact": unk_exact,
            "reenc_97_ok": True,
            "elapsed_s": res["elapsed_s"],
        })
    return results


# ===========================================================================
# 5. Main
# ===========================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/4] Official ACA Nicodemus.pdf Worked Example ===", flush=True)
    aca = verify_aca_example()
    print(f"  ACA CAT example: 23/23 exact={aca['exact_23_of_23']}, pdf_sha256={aca['pdf_sha256_prefix']}", flush=True)

    print("\n=== [2/4] Tiny-Alphabet Exhaustive Full-Keyword Oracle (M=4, w=4, unconstrained col 1) ===", flush=True)
    tiny = run_tiny_alphabet_oracle()
    print(f"  Tiny oracle: {tiny}", flush=True)

    print("\n=== [3/4] Three 97-Char Blind Synthetic Positives (w=8,9,10, Repeated Off-Dict Keys) ===", flush=True)
    syns = run_synthetic_positives()
    for s in syns:
        print(
            f"  {s['name']} ({s['keyword']}): recovered={s['true_key_recovered']} "
            f"total_hits={s['total_hits_across_w8_10']} unk73={s['unknown_73_exact']}/73 "
            f"reenc97={s['reenc_97_ok']} ({s['elapsed_s']}s)",
            flush=True,
        )

    print("\n=== [4/4] Real K4 Exhaustive Coupled Nicodemus Scan (w=8, 9, 10; 5-row blocks) ===", flush=True)
    k4 = run_nico_rs(K4_CIPHERTEXT, min_w=8, max_w=10, threads=6)
    tot_orders = sum(pw["counted_orders"] for pw in k4["per_width"])
    tot_can_evals = sum(pw["canonical_evals"] for pw in k4["per_width"])
    tot_ext_evals = sum(pw["extension_evals"] for pw in k4["per_width"])
    tot_can_hits = sum(pw["canonical_hits"] for pw in k4["per_width"])
    tot_ext_hits = sum(pw["extension_hits"] for pw in k4["per_width"])
    for pw in k4["per_width"]:
        print(
            f"  w={pw['width']}: counted_orders={pw['counted_orders']:,}, "
            f"can_evals={pw['canonical_evals']:,} (col_ok={pw['col_consistent_canonical']}, hits={pw['canonical_hits']}), "
            f"ext_evals={pw['extension_evals']:,} (col_ok={pw['col_consistent_extension']}, hits={pw['extension_hits']}), "
            f"elapsed={pw['elapsed_s']}s",
            flush=True,
        )
    print(
        f"  TOTAL Real K4: orders={tot_orders:,}, can_evals={tot_can_evals:,} (hits={tot_can_hits}), "
        f"ext_evals={tot_ext_evals:,} (hits={tot_ext_hits}), elapsed={k4['elapsed_s']}s",
        flush=True,
    )

    out = {
        "aca_worked_example": aca,
        "tiny_alphabet_oracle": tiny,
        "synthetic_97char_positives": syns,
        "real_k4_coupled_nicodemus_w8_10": k4,
        "totals": {
            "counted_orders": tot_orders,
            "canonical_evals": tot_can_evals,
            "extension_evals": tot_ext_evals,
            "total_evals": tot_can_evals + tot_ext_evals,
            "canonical_hits": tot_can_hits,
            "extension_hits": tot_ext_hits,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. Wrote {OUT_JSON.name} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
