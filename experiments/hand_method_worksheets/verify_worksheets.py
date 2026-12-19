#!/usr/bin/env python3
"""Reproducible worked-worksheet instrumentation & single-error propagation verifier.

Instruments separate resource units (table/key setup, lookups, character writes,
modular arithmetic/index updates, working memory) and measures exact single-character
ciphertext substitution error propagation across all 25 wrong letters at every position
for each modeled classical/hand-executable cipher family.

Standard library + k4 package only. No registry edits.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import decrypt_k3_steps

PT_97 = (
    "ANCIENTASTRONOMERSTRACKEDFAINTCOMETSACROSSWINTERSKIESCAREFULLY"
    "RECORDINGEVERYPOSITIONAMONGTHESTARS"
)
assert len(PT_97) == 97 and all("A" <= c <= "Z" for c in PT_97)

VOWELS = frozenset("AEIOU")
STD_IDX = {c: i for i, c in enumerate(STD_ALPHABET)}
KRY_IDX = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}


def columnar_perm(n: int, w: int, order: list[int]) -> list[int]:
    out = []
    for col in order:
        i = col
        while i < n:
            out.append(i)
            i += w
    return out


def measure_error_prop(ct: str, pt_true: str, decrypt_fn) -> dict:
    """Measure exact PT corruption counts over all len(ct) x 25 single-char CT substitutions."""
    n = len(ct)
    assert decrypt_fn(ct) == pt_true, "Round-trip failed before error-prop test!"
    corrupted_counts = []
    local_only = 0
    two_only = 0
    persistent_gt2 = 0
    for pos in range(n):
        orig = ct[pos]
        for alt in STD_ALPHABET:
            if alt == orig:
                continue
            ct_mut = ct[:pos] + alt + ct[pos + 1 :]
            pt_mut = decrypt_fn(ct_mut)
            diff = sum(1 for a, b in zip(pt_true, pt_mut) if a != b)
            corrupted_counts.append(diff)
            if diff == 1:
                local_only += 1
            elif diff == 2:
                two_only += 1
            elif diff > 2:
                persistent_gt2 += 1
    total = len(corrupted_counts)
    return {
        "trials": total,
        "min_corrupted": min(corrupted_counts),
        "median_corrupted": statistics.median(corrupted_counts),
        "mean_corrupted": round(statistics.mean(corrupted_counts), 2),
        "max_corrupted": max(corrupted_counts),
        "frac_exact_1": round(local_only / total, 4),
        "frac_exact_2": round(two_only / total, 4),
        "frac_gt_2": round(persistent_gt2 / total, 4),
    }


def main() -> None:
    results = {}

    # 1. K1/K2 Quagmire III (p=7, key COMPASS, KRYPTOS alphabet, 97 chars)
    key7 = "COMPASS"
    def enc_q3(pt):
        return "".join(KRYPTOS_ALPHABET[(KRY_IDX[p] + KRY_IDX[key7[i % 7]]) % 26] for i, p in enumerate(pt))
    def dec_q3(ct):
        return "".join(KRYPTOS_ALPHABET[(KRY_IDX[c] - KRY_IDX[key7[i % 7]]) % 26] for i, c in enumerate(ct))
    ct_q3 = enc_q3(PT_97)
    results["k1_k2_quagmire3_97"] = {
        "length": 97,
        "ct_prefix_20": ct_q3[:20],
        "units_per_message": {"lookups": 97, "writes": 97, "arith": 97, "working_sheets": 1, "state_regs": 1},
        "setup": {"pre_supplied_tableau": 0, "construct_7row_strip_writes": 7 * 26, "construct_full_26x26_writes": 26 * 26},
        "error_prop_single_ct_sub": measure_error_prop(ct_q3, PT_97, dec_q3),
    }

    # 2. K3 actual 336-char 2-stage matrix rotation (k4/k123.py: 14x24 -> 24x14 -> 42x8 -> 8x42)
    k3 = decrypt_k3_steps()
    k3_ct = k3["ciphertext"]
    k3_pt = k3["plaintext"]
    assert len(k3_ct) == 336 and len(k3_pt) == 336
    k3_order = [v["orig"] for row in k3["steps"][-1]["grid"] for v in row]
    def dec_k3(ct):
        return "".join(ct[j] for j in k3_order)
    results["k3_actual_336"] = {
        "length": 336,
        "shape_in_k4_k123_py": "14x24 -> rotCW(24x14) -> 42x8 -> rotCW(8x42)",
        "units_per_message": {
            "lookups": 0,
            "writes_explicit_3pass": 336 * 3,
            "writes_direct_read_2pass": 336 * 2,
            "arith": 0,
            "working_sheets": 2,
            "state_regs": 0,
        },
        "setup": {"pre_supplied_grid": 0, "draw_2_grids": 2},
        "error_prop_single_ct_sub": measure_error_prop(k3_ct, k3_pt, dec_k3),
    }

    # 3. Single ragged columnar (w=11) + periodic sub (p=7), 97 chars (Sub->Trans)
    ord11 = [3, 0, 7, 1, 9, 4, 10, 2, 6, 8, 5]
    p11 = columnar_perm(97, 11, ord11)
    def enc_scol(pt):
        mid = enc_q3(pt)
        return "".join(mid[j] for j in p11)
    def dec_scol(ct):
        mid = [""] * 97
        for i, j in enumerate(p11):
            mid[j] = ct[i]
        return dec_q3("".join(mid))
    ct_scol = enc_scol(PT_97)
    results["single_col_w11_plus_p7_97"] = {
        "length": 97,
        "ct_prefix_20": ct_scol[:20],
        "units_per_message": {"lookups": 97, "writes": 97 * 3, "writes_fused": 97 * 2, "arith": 97, "working_sheets": 1, "state_regs": 1},
        "setup": {"col_rank_derivation": 11, "tableau_pre_supplied": 0, "tableau_7row_writes": 182},
        "error_prop_single_ct_sub": measure_error_prop(ct_scol, PT_97, dec_scol),
    }

    # 4. Double ragged columnar (w1=9, w2=10) + periodic sub (p=7), 97 chars
    ord9 = [4, 1, 7, 0, 8, 3, 6, 2, 5]
    ord10 = [5, 2, 9, 0, 6, 1, 8, 3, 7, 4]
    p9 = columnar_perm(97, 9, ord9)
    p10 = columnar_perm(97, 10, ord10)
    def enc_dcol(pt):
        m1 = enc_q3(pt)
        m2 = "".join(m1[j] for j in p9)
        return "".join(m2[j] for j in p10)
    def dec_dcol(ct):
        m2 = [""] * 97
        for i, j in enumerate(p10):
            m2[j] = ct[i]
        m1 = [""] * 97
        for i, j in enumerate(p9):
            m1[j] = m2[i]
        return dec_q3("".join(m1))
    ct_dcol = enc_dcol(PT_97)
    results["double_col_w9_w10_plus_p7_97"] = {
        "length": 97,
        "ct_prefix_20": ct_dcol[:20],
        "units_per_message": {"lookups": 97, "writes": 97 * 4, "writes_fused": 97 * 3, "arith": 97, "working_sheets": 2, "state_regs": 1},
        "setup": {"col_rank_derivation": 19, "tableau_pre_supplied": 0, "tableau_7row_writes": 182},
        "error_prop_single_ct_sub": measure_error_prop(ct_dcol, PT_97, dec_dcol),
    }

    # 5A. Cumulative CT-feedback dial: s_{i+1} = (s_i + w(C_i)) mod 26, vowel=+1, consonant=+2
    def w_vc(ch):
        return 1 if ch in VOWELS else 2
    def enc_ct_cum(pt):
        s = 0
        out = []
        for p in pt:
            c = KRYPTOS_ALPHABET[(KRY_IDX[p] + s) % 26]
            out.append(c)
            s = (s + w_vc(c)) % 26
        return "".join(out)
    def dec_ct_cum(ct):
        s = 0
        out = []
        for c in ct:
            p = KRYPTOS_ALPHABET[(KRY_IDX[c] - s) % 26]
            out.append(p)
            s = (s + w_vc(c)) % 26
        return "".join(out)
    ct_cum = enc_ct_cum(PT_97)
    results["cumulative_ct_feedback_97"] = {
        "length": 97,
        "ct_prefix_20": ct_cum[:20],
        "rule": "s_{i+1} = (s_i + w(C_i)) mod 26, vowel=+1, consonant=+2",
        "units_per_message": {"lookups": 97, "writes": 97, "arith": 97 * 2, "working_sheets": 1, "state_regs": 2},
        "setup": {"pre_supplied_strip": 0, "construct_strip_writes": 26},
        "error_prop_single_ct_sub": measure_error_prop(ct_cum, PT_97, dec_ct_cum),
    }

    # 5B. Non-cumulative CT-autokey (lag L=1): s_i = C_{i-1} (contrast: genuinely self-synchronizing!)
    def enc_ct_ak(pt):
        prev = 0
        out = []
        for p in pt:
            c_i = (KRY_IDX[p] + prev) % 26
            out.append(KRYPTOS_ALPHABET[c_i])
            prev = c_i
        return "".join(out)
    def dec_ct_ak(ct):
        prev = 0
        out = []
        for c in ct:
            c_i = KRY_IDX[c]
            out.append(KRYPTOS_ALPHABET[(c_i - prev) % 26])
            prev = c_i
        return "".join(out)
    ct_ak = enc_ct_ak(PT_97)
    results["noncumulative_ct_autokey_lag1_97"] = {
        "length": 97,
        "ct_prefix_20": ct_ak[:20],
        "rule": "s_i = C_{i-1} (non-cumulative lag-1 CT autokey)",
        "units_per_message": {"lookups": 97, "writes": 97, "arith": 97, "working_sheets": 1, "state_regs": 1},
        "setup": {"pre_supplied_strip": 0, "construct_strip_writes": 26},
        "error_prop_single_ct_sub": measure_error_prop(ct_ak, PT_97, dec_ct_ak),
    }

    # 6. Cumulative PT-feedback dial: s_{i+1} = (s_i + w(P_i)) mod 26, vowel=+1, consonant=+2
    def enc_pt_cum(pt):
        s = 0
        out = []
        for p in pt:
            c = KRYPTOS_ALPHABET[(KRY_IDX[p] + s) % 26]
            out.append(c)
            s = (s + w_vc(p)) % 26
        return "".join(out)
    def dec_pt_cum(ct):
        s = 0
        out = []
        for c in ct:
            p = KRYPTOS_ALPHABET[(KRY_IDX[c] - s) % 26]
            out.append(p)
            s = (s + w_vc(p)) % 26
        return "".join(out)
    ct_pt_cum = enc_pt_cum(PT_97)
    results["cumulative_pt_feedback_97"] = {
        "length": 97,
        "ct_prefix_20": ct_pt_cum[:20],
        "rule": "s_{i+1} = (s_i + w(P_i)) mod 26, vowel=+1, consonant=+2",
        "units_per_message": {"lookups": 97, "writes": 97, "arith": 97 * 2, "working_sheets": 1, "state_regs": 2},
        "setup": {"pre_supplied_strip": 0, "construct_strip_writes": 26},
        "error_prop_single_ct_sub": measure_error_prop(ct_pt_cum, PT_97, dec_pt_cum),
    }

    # 7. Book running key (97-char excerpt from Carter 1923 Vol I + fixed tableau)
    book_key = (
        "NTHECENTRALPORTIONOFITCONSISTEDOFALARGESHRINESHAPEDCHESTCOMPLETELY"
        "OVERLAIDWITHGOLDANDSURMOUNTEDBY"
    )
    assert len(book_key) == 97
    def enc_rk(pt):
        return "".join(KRYPTOS_ALPHABET[(KRY_IDX[p] + KRY_IDX[k]) % 26] for p, k in zip(pt, book_key))
    def dec_rk(ct):
        return "".join(KRYPTOS_ALPHABET[(KRY_IDX[c] - KRY_IDX[k]) % 26] for c, k in zip(ct, book_key))
    ct_rk = enc_rk(PT_97)
    results["book_running_key_97"] = {
        "length": 97,
        "ct_prefix_20": ct_rk[:20],
        "units_per_message": {"lookups": 97 * 2, "writes": 97, "writes_with_key_copy": 97 * 2, "arith": 0, "working_sheets": 1, "state_regs": 1},
        "setup": {"pre_supplied_book_and_tableau": 0},
        "error_prop_single_ct_sub": measure_error_prop(ct_rk, PT_97, dec_rk),
    }

    # 8. Pre-specified M-209 paper emulation (6 wheels [26,25,23,21,19,17], fixed pins/lugs pre-supplied)
    wheel_lens = [26, 25, 23, 21, 19, 17]
    # Fixed deterministic pin settings (~50% active) and canonical lug counts [1,2,3,4,6,11] summing to 27
    pins = [[(i + w) % 2 for i in range(L)] for w, L in enumerate(wheel_lens)]
    lugs = [1, 2, 3, 4, 6, 11]
    def m209_stream(n):
        ks = []
        for t in range(n):
            disp = sum(lugs[w] for w, L in enumerate(wheel_lens) if pins[w][t % L] == 1) % 26
            ks.append(disp)
        return ks
    m209_ks = m209_stream(97)
    def enc_m209(pt):
        return "".join(STD_ALPHABET[(m209_ks[i] - STD_IDX[p]) % 26] for i, p in enumerate(pt))
    def dec_m209(ct):
        return "".join(STD_ALPHABET[(m209_ks[i] - STD_IDX[c]) % 26] for i, c in enumerate(ct))
    ct_m209 = enc_m209(PT_97)
    results["m209_paper_emulation_97"] = {
        "length": 97,
        "ct_prefix_20": ct_m209[:20],
        "units_per_message": {
            "lookups": 97 * 6 + 97,  # 6 wheel-pin lookups + 1 Beaufort lookup per char
            "writes": 97 * 2,        # shift note + output char
            "arith": 97 * 6 + 97,    # 6 pointer advances + 1 displacement sum mod 26
            "working_sheets": 2,     # pin/lug key sheet + message worksheet
            "state_regs": 6,         # 6 wheel pointers
        },
        "setup": {"pre_supplied_key_sheet": 0, "construct_pin_strips_writes": sum(wheel_lens) + 27},
        "error_prop_single_ct_sub": measure_error_prop(ct_m209, PT_97, dec_m209),
    }

    out = EXP_DIR / "worksheet_counts.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[worksheets] Verified all {len(results)} models -> {out}")
    for name, d in results.items():
        ep = d["error_prop_single_ct_sub"]
        print(
            f"  {name:34s} | units={d['units_per_message']} | "
            f"err_prop: min={ep['min_corrupted']} med={ep['median_corrupted']} mean={ep['mean_corrupted']} "
            f"max={ep['max_corrupted']} (f1={ep['frac_exact_1']}, f2={ep['frac_exact_2']}, f>2={ep['frac_gt_2']})"
        )


if __name__ == "__main__":
    main()
