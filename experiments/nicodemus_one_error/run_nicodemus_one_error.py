#!/usr/bin/env python3
"""Exhaustive Exact 1-Ciphertext-Error Robustness Test for Coupled ACA Nicodemus
(5-row blocks, N = 97 no padding, widths w = 8, 9, 10, 12 variants).

1. Small exhaustive direct 1-letter CT substitution oracle (M=4, w=4, n=12, 2 cribs/col):
   Directly enumerates all 12 x 3 = 36 1-CT-letter replacements x 4^4 = 256 full keywords x 3 modes
   and verifies 100% exact set-equality with the lossless 23-of-24 crib-drop solver.
2. Three independent planted 97-char controls:
   - Planted 1 (w=8, Canonical STD/STD/Vig): 1 CT error at a crib-mapped CT index -> 0 zero-error
     hits, exact 1-error repair recovered, 97/97 re-encryption differs at exactly 1 CT index.
   - Planted 2 (w=10, Extension STD/KRYPTOS/Beau): 1 CT error at a crib-mapped CT index -> exact
     1-error repair recovered, 97/97 re-encryption differs at exactly 1 CT index.
   - Planted 3 (w=9, Extension KRYPTOS/STD/VarBeau): 1 CT error at an UNMAPPED CT index -> still
     admits a 0-error key (explicit control for cases admitting zero-error keys).
3. Real K4 exhaustive w=8, 9, 10 scan (4,032,000 actual counted column orders x 12 variants =
   48,384,000 exact evaluations), reporting Canonical separately from Extensions.
   If 0 witnesses -> exact lower bound d >= 2; stop cleanly without widening edit budget.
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
from experiments.nicodemus_coupled_exact.run_nicodemus import (
    indep_nicodemus_decrypt,
    indep_nicodemus_encrypt,
)

OUT_DIR = Path(__file__).resolve().parent
NICO1_EXE = OUT_DIR / "nico1_rs" / "target" / "release" / "nico1_rs.exe"
OUT_JSON = OUT_DIR / "nicodemus_one_error_results.json"

N_K4 = 97
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


def run_nico1_rs(ct: str, min_w: int = 8, max_w: int = 10, threads: int = 6) -> dict[str, Any]:
    out = subprocess.check_output(
        [str(NICO1_EXE), "--ct", ct, "--min-w", str(min_w), "--max-w", str(max_w), "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


# ===========================================================================
# 1. Small Exhaustive Direct 1-Letter CT Substitution Oracle (M=4, w=4, n=12)
# ===========================================================================

def run_small_direct_1sub_oracle() -> dict[str, Any]:
    alpha4 = "ABCD"
    m_size = 4
    w = 4
    n = 12
    a2i = {c: i for i, c in enumerate(alpha4)}
    pt_true = "ABCDABDCBACD"
    kw_true = "CBBA"
    crib_pos = [0, 1, 2, 3, 4, 5, 6, 7]  # 2 cribs per column (all 4 cols covered)
    cribs = {p: pt_true[p] for p in crib_pos}

    ct_clean = indep_nicodemus_encrypt(pt_true, kw_true, alpha4, alpha4, "Vig", block_size=5)
    # Corrupt ONE crib-mapped CT position (pt pos 5 -> sigma[5])
    co_true = keyword_to_col_order(kw_true, alpha4)
    sigma_true = invert_perm(nicodemus_pi(w, co_true, 5, length=n))
    j_corrupt = sigma_true[5]
    bad_ch = alpha4[(a2i[ct_clean[j_corrupt]] + 1) % m_size]
    ct_bad = ct_clean[:j_corrupt] + bad_ch + ct_clean[j_corrupt + 1 :]

    # First verify 0-error hits on ct_bad
    zero_err_hits = []
    for kw_t in itertools.product(alpha4, repeat=w):
        kw = "".join(kw_t)
        for mode in ("Vig", "VarBeau", "Beau"):
            pt_d = indep_nicodemus_decrypt(ct_bad, kw, alpha4, alpha4, mode, block_size=5)
            if all(pt_d[p] == ch for p, ch in cribs.items()):
                zero_err_hits.append((kw, mode))

    # 1) Direct exhaustive 1-letter CT substitution over ALL 12 positions x 3 alt letters x 256 keywords x 3 modes
    direct_repairs: set[tuple[str, str, int, str]] = set()
    unmapped_rescues = 0
    total_direct = 0
    for j in range(n):
        for alt in alpha4:
            if alt == ct_bad[j]:
                continue
            ct_mut = ct_bad[:j] + alt + ct_bad[j + 1 :]
            for kw_t in itertools.product(alpha4, repeat=w):
                kw = "".join(kw_t)
                co = keyword_to_col_order(kw, alpha4)
                sig = invert_perm(nicodemus_pi(w, co, 5, length=n))
                mapped_ct = {sig[p] for p in crib_pos}
                for mode in ("Vig", "VarBeau", "Beau"):
                    total_direct += 1
                    pt_d = indep_nicodemus_decrypt(ct_mut, kw, alpha4, alpha4, mode, block_size=5)
                    if all(pt_d[p] == ch for p, ch in cribs.items()):
                        if j not in mapped_ct:
                            unmapped_rescues += 1
                        else:
                            direct_repairs.add((kw, mode, j, alt))

    # 2) Lossless 7-of-8 crib-drop solver over all w!=24 orders x 3 modes
    drop_repairs: set[tuple[str, str, int, str]] = set()
    for co in itertools.permutations(range(w)):
        sig = invert_perm(nicodemus_pi(w, co, 5, length=n))
        for mode in ("Vig", "VarBeau", "Beau"):
            for drop_p in crib_pos:
                col_k: list[int | None] = [None] * w
                ok = True
                for p, ch in cribs.items():
                    if p == drop_p:
                        continue
                    cv, pv = a2i[ct_bad[sig[p]]], a2i[ch]
                    kv = (cv - pv) % m_size if mode == "Vig" else ((pv - cv) % m_size if mode == "VarBeau" else (cv + pv) % m_size)
                    c = p % w
                    if col_k[c] is None:
                        col_k[c] = kv
                    elif col_k[c] != kv:
                        ok = False
                        break
                if not ok or any(v is None for v in col_k):
                    continue
                kw = "".join(alpha4[v] for v in col_k)  # type: ignore[arg-type]
                if keyword_to_col_order(kw, alpha4) != co:
                    continue
                j_err = sig[drop_p]
                pv = a2i[cribs[drop_p]]
                kv = col_k[drop_p % w]  # type: ignore[assignment]
                new_cv = (pv + kv) % m_size if mode == "Vig" else ((pv - kv) % m_size if mode == "VarBeau" else (kv - pv) % m_size)
                new_ch = alpha4[new_cv]
                if new_ch != ct_bad[j_err]:
                    drop_repairs.add((kw, mode, j_err, new_ch))

    assert direct_repairs == drop_repairs, f"Small 1-sub oracle mismatch: {len(direct_repairs)} vs {len(drop_repairs)}"
    assert (kw_true, "Vig", j_corrupt, ct_clean[j_corrupt]) in direct_repairs
    # Any unmapped rescue can ONLY occur for (kw, mode) that already had a 0-error hit!
    assert unmapped_rescues == len(zero_err_hits) * (n - len(crib_pos)) * (m_size - 1)
    return {
        "m_size": m_size, "w": w, "n": n,
        "total_direct_1sub_checks": total_direct,
        "zero_error_hits_on_corrupted": len(zero_err_hits),
        "direct_crib_mapped_repairs": len(direct_repairs),
        "drop_solver_repairs": len(drop_repairs),
        "unmapped_rescues_count": unmapped_rescues,
        "exact_set_equality": True,
        "true_repair_recovered": True,
    }


# ===========================================================================
# 2. Three Independent Planted 97-Char Controls (Mapped & Unmapped Errors)
# ===========================================================================

def verify_1err_witness_independent(ct_orig: str, w_obj: dict[str, Any]) -> tuple[str, int]:
    """Independently decrypt repaired CT and re-encrypt; verify Hamming distance == 1 from ct_orig."""
    j_err = w_obj["err_ct_pos"]
    new_ch = w_obj["new_ct_ch"]
    assert ct_orig[j_err] == w_obj["orig_ct_ch"] and new_ch != ct_orig[j_err]
    ct_rep = ct_orig[:j_err] + new_ch + ct_orig[j_err + 1 :]
    sub_a = ALPHABETS[w_obj["sub_alpha"]]
    sort_a = ALPHABETS[w_obj["sort_alpha"]]
    kw = w_obj["key_chars"]
    assert list(keyword_to_col_order(kw, sort_a)) == w_obj["col_order"]
    pt_rec = indep_nicodemus_decrypt(ct_rep, kw, sub_a, sort_a, w_obj["mode"], block_size=5)
    assert all(pt_rec[p] == ch for p, ch in CRIB_CHARS.items())
    ct_re = indep_nicodemus_encrypt(pt_rec, kw, sub_a, sort_a, w_obj["mode"], block_size=5)
    assert ct_re == ct_rep
    diffs = [i for i in range(len(ct_orig)) if ct_re[i] != ct_orig[i]]
    assert diffs == [j_err], f"Expected exact 1 diff at {j_err}, got {diffs}"
    return pt_rec, len(diffs)


def run_planted_97_controls() -> list[dict[str, Any]]:
    pt = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHANNE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(pt) == N_K4
    specs = [
        ("planted1_mapped_w8_canonical",   "QZZXABBA",   "STD",     "STD",     "Vig",     65, True),
        ("planted2_mapped_w10_ext_Beau",   "YRRTTKOOZZ", "STD",     "KRYPTOS", "Beau",    25, True),
        ("planted3_unmapped_w9_ext_Var",   "MKKPPZAAQ",  "KRYPTOS", "STD",     "VarBeau",  5, False),
    ]
    results = []
    for name, kw, sub_a, sort_a, mode, err_pt_pos, is_mapped_crib in specs:
        w = len(kw)
        ct_clean = indep_nicodemus_encrypt(pt, kw, ALPHABETS[sub_a], ALPHABETS[sort_a], mode, block_size=5)
        co = keyword_to_col_order(kw, ALPHABETS[sort_a])
        sigma = invert_perm(nicodemus_pi(w, co, 5, length=N_K4))
        j_err = sigma[err_pt_pos]
        orig_ch = ct_clean[j_err]
        bad_ch = STD_ALPHABET[(STD_ALPHABET.index(orig_ch) + 7) % 26]
        ct_bad = ct_clean[:j_err] + bad_ch + ct_clean[j_err + 1 :]

        res = run_nico1_rs(ct_bad, min_w=8, max_w=10, threads=6)
        wits_0 = [x for x in res["witnesses"] if x["n_errors"] == 0]
        wits_1 = [x for x in res["witnesses"] if x["n_errors"] == 1]

        if is_mapped_crib:
            assert len(wits_0) == 0, f"{name} unexpectedly had 0-error hits!"
            matched = next(
                (x for x in wits_1 if x["key_chars"] == kw and x["sub_alpha"] == sub_a
                 and x["sort_alpha"] == sort_a and x["mode"] == mode and x["err_ct_pos"] == j_err
                 and x["new_ct_ch"] == orig_ch),
                None,
            )
            assert matched is not None, f"{name} failed to recover exact 1-error repair!"
            pt_rec, n_diff = verify_1err_witness_independent(ct_bad, matched)
            assert pt_rec == pt and n_diff == 1
            results.append({
                "name": name, "error_type": "crib_mapped", "width": w, "keyword": kw,
                "setting": f"{sub_a}/{sort_a}/{mode}",
                "err_pt_pos_1based": err_pt_pos + 1, "err_ct_pos_1based": j_err + 1,
                "zero_error_hits": len(wits_0), "one_error_hits": len(wits_1),
                "true_repair_recovered": True, "reenc_diff_count": n_diff, "pt_exact_97": True,
                "elapsed_s": res["elapsed_s"],
            })
        else:
            # Unmapped CT error: true key MUST appear as a 0-error hit!
            matched0 = next(
                (x for x in wits_0 if x["key_chars"] == kw and x["sub_alpha"] == sub_a
                 and x["sort_alpha"] == sort_a and x["mode"] == mode),
                None,
            )
            assert matched0 is not None, f"{name} unmapped error did not admit true 0-error key!"
            pt_rec = indep_nicodemus_decrypt(ct_bad, kw, ALPHABETS[sub_a], ALPHABETS[sort_a], mode, block_size=5)
            # Decrypted plaintext matches true plaintext at all 96 positions except err_pt_pos!
            diffs_pt = [i for i in range(N_K4) if pt_rec[i] != pt[i]]
            assert diffs_pt == [err_pt_pos]
            results.append({
                "name": name, "error_type": "unmapped_non_crib", "width": w, "keyword": kw,
                "setting": f"{sub_a}/{sort_a}/{mode}",
                "err_pt_pos_1based": err_pt_pos + 1, "err_ct_pos_1based": j_err + 1,
                "zero_error_hits": len(wits_0), "one_error_hits": len(wits_1),
                "admits_zero_error_true_key": True, "pt_diff_positions_1based": [err_pt_pos + 1],
                "elapsed_s": res["elapsed_s"],
            })
    return results


# ===========================================================================
# 3. Main
# ===========================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/3] Small Exhaustive Direct 1-Letter CT Substitution Oracle (M=4, w=4, n=12) ===", flush=True)
    oracle = run_small_direct_1sub_oracle()
    print(f"  Oracle: {oracle}", flush=True)

    print("\n=== [2/3] Three Independent Planted 97-Char Controls (Mapped & Unmapped CT Errors) ===", flush=True)
    planted = run_planted_97_controls()
    for p in planted:
        print(f"  {p['name']} ({p['error_type']}): 0err={p['zero_error_hits']} 1err={p['one_error_hits']} ({p['elapsed_s']}s)", flush=True)

    print("\n=== [3/3] Real K4 Exhaustive 1-CT-Error Coupled Nicodemus Scan (w=8, 9, 10; 12 variants) ===", flush=True)
    k4 = run_nico1_rs(K4_CIPHERTEXT, min_w=8, max_w=10, threads=6)

    # Deduplicate any witnesses by (width, sub_alpha, sort_alpha, mode, key_chars, err_ct_pos, new_ct_ch)
    uniq_wits = {}
    for w_obj in k4["witnesses"]:
        if w_obj["n_errors"] == 1:
            pt_rec, n_diff = verify_1err_witness_independent(K4_CIPHERTEXT, w_obj)
            w_obj["pt_97"] = pt_rec
            w_obj["reenc_diff_count"] = n_diff
        k_tup = (w_obj["width"], w_obj["sub_alpha"], w_obj["sort_alpha"], w_obj["mode"],
                 w_obj["key_chars"], w_obj["err_ct_pos"], w_obj["new_ct_ch"])
        uniq_wits[k_tup] = w_obj

    tot_orders = sum(pw["counted_orders"] for pw in k4["per_width"])
    tot_can_evals = sum(pw["can_evals"] for pw in k4["per_width"])
    tot_ext_evals = sum(pw["ext_evals"] for pw in k4["per_width"])
    tot_can_1err = sum(pw["can_1err_hits"] for pw in k4["per_width"])
    tot_ext_1err = sum(pw["ext_1err_hits"] for pw in k4["per_width"])
    tot_can_col_ok = sum(pw["can_1err_col_ok"] for pw in k4["per_width"])
    tot_ext_col_ok = sum(pw["ext_1err_col_ok"] for pw in k4["per_width"])

    for pw in k4["per_width"]:
        print(
            f"  w={pw['width']}: orders={pw['counted_orders']:,}, "
            f"can(evals={pw['can_evals']:,}, 1err_col_ok={pw['can_1err_col_ok']}, 1err_hits={pw['can_1err_hits']}), "
            f"ext(evals={pw['ext_evals']:,}, 1err_col_ok={pw['ext_1err_col_ok']}, 1err_hits={pw['ext_1err_hits']}), "
            f"elapsed={pw['elapsed_s']}s",
            flush=True,
        )
    print(
        f"  TOTAL Real K4: orders={tot_orders:,}, can_1err_hits={tot_can_1err}, ext_1err_hits={tot_ext_1err}, "
        f"unique_witnesses={len(uniq_wits)}, elapsed={k4['elapsed_s']}s",
        flush=True,
    )

    out = {
        "small_direct_1sub_oracle": oracle,
        "planted_97char_controls": planted,
        "real_k4_one_error_w8_10": k4,
        "dedup_witnesses": list(uniq_wits.values()),
        "totals": {
            "counted_orders": tot_orders,
            "can_evals": tot_can_evals,
            "ext_evals": tot_ext_evals,
            "total_evals": tot_can_evals + tot_ext_evals,
            "can_1err_col_ok": tot_can_col_ok,
            "ext_1err_col_ok": tot_ext_col_ok,
            "can_1err_hits": tot_can_1err,
            "ext_1err_hits": tot_ext_1err,
            "unique_witnesses": len(uniq_wits),
            "exact_edit_distance_lower_bound": 2 if len(uniq_wits) == 0 else 1,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. Wrote {OUT_JSON.name} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
