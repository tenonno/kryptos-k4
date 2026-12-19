#!/usr/bin/env python3
"""Scoped Geometry & 26-Offset Indicator Companion for token_prior/REPORT.md.

Preserves token_prior/results.json untouched; writes geometry_companion_results.json.
Computes:
  1. Exact 13+11 mask (positions 21..33 and 63..73, signed spacing 42) in BOTH
     forward and reversed orientations across all 4 held-out evaluation books,
     with exact admissible window denominators and per-work cluster bounds.
  2. Exact 26-offset indicator displacement minima (min over all 26 cyclic shifts
     delta in 0..25 x {STD, KRYPTOS} x {vig, beau, var}) for BC (11), ENE (13),
     and combined 24 — strictly separating per-block minima from single-mode 24-char
     minima, and calibrating against 500 matched K4-multiplicity-preserving shuffles.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT
from experiments.running_key_followup.sources.run_experiments import (
    ALPHABETS,
    ALPHA_MAP,
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.token_prior.fetch_corpus import (
    CACHE_DIR,
    MANIFEST_PATH,
    strip_pg_boilerplate,
)
from experiments.running_key_followup.token_prior.run_token_prior import (
    LEN_VARIANTS_15,
    recover_word_len_idx,
    tokenize_book,
    words_to_streams,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "geometry_companion_results.json"


def compute_26offset_minima(ct: str) -> dict[str, Any]:
    """Compute exact minima over ALL 26 cyclic indicator displacements delta in 0..25
    under direct additive length mod 26 (STD & KRYPTOS x {vig, beau, var}) AND
    under L-RANK-KRY (A=1..Z=26 letter rank in KRYPTOS + 26 indicator shifts).
    """
    ct_bc = ct[BC_START : BC_START + 11]
    ct_ene = ct[ENE_START : ENE_START + 13]

    # Collect per-block and single-mode-24 minima across all (alpha, conv, mode, delta)
    # Note: for L-ADD, delta in 0..25 subsumes 0-based and 1-based!
    min_max_bc = 26
    min_max_ene = 26
    min_max_24_same_mode = 26
    min_cnt15_24_same_mode = 24
    min_cnt20_24_same_mode = 24
    best_24_spec = ""

    for alpha_name in ("KRYPTOS", "STD"):
        alpha = ALPHABETS[alpha_name]
        mp = ALPHA_MAP[alpha_name]
        convs = ("L-ADD", "L-RANK-KRY") if alpha_name == "KRYPTOS" else ("L-ADD",)
        for mode in ("vigenere", "beaufort", "variant"):
            # Base shifts (delta = 0)
            s_bc = np.array(
                [
                    (mp[c] - mp[p]) % 26 if mode == "vigenere"
                    else ((mp[c] + mp[p]) % 26 if mode == "beaufort" else (mp[p] - mp[c]) % 26)
                    for c, p in zip(ct_bc, BC_WORD)
                ],
                dtype=np.int32,
            )
            s_ene = np.array(
                [
                    (mp[c] - mp[p]) % 26 if mode == "vigenere"
                    else ((mp[c] + mp[p]) % 26 if mode == "beaufort" else (mp[p] - mp[c]) % 26)
                    for c, p in zip(ct_ene, ENE_WORD)
                ],
                dtype=np.int32,
            )
            for conv in convs:
                for delta in range(26):
                    sh_bc = (s_bc - delta) % 26
                    sh_ene = (s_ene - delta) % 26
                    if conv == "L-ADD":
                        l_bc = sh_bc + 1  # 1..26
                        l_ene = sh_ene + 1
                    else:
                        l_bc = np.array([ord(alpha[x]) - 64 for x in sh_bc], dtype=np.int32)
                        l_ene = np.array([ord(alpha[x]) - 64 for x in sh_ene], dtype=np.int32)
                    mb = int(l_bc.max())
                    me = int(l_ene.max())
                    m24 = max(mb, me)
                    c15 = int(np.sum(l_bc >= 15) + np.sum(l_ene >= 15))
                    c20 = int(np.sum(l_bc >= 20) + np.sum(l_ene >= 20))
                    if mb < min_max_bc:
                        min_max_bc = mb
                    if me < min_max_ene:
                        min_max_ene = me
                    if m24 < min_max_24_same_mode:
                        min_max_24_same_mode = m24
                        best_24_spec = f"{alpha_name}/{conv}/{mode}/delta={delta}"
                    if c15 < min_cnt15_24_same_mode:
                        min_cnt15_24_same_mode = c15
                    if c20 < min_cnt20_24_same_mode:
                        min_cnt20_24_same_mode = c20

    return {
        "min_max_bc_across_26offsets": min_max_bc,
        "min_max_ene_across_26offsets": min_max_ene,
        "min_max_24_single_mode_across_26offsets": min_max_24_same_mode,
        "best_24_spec": best_24_spec,
        "min_cnt_ge15_single_mode_across_26offsets": min_cnt15_24_same_mode,
        "min_cnt_ge20_single_mode_across_26offsets": min_cnt20_24_same_mode,
    }


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. Fixed 15-variant K4 minima (separate per-block vs single-mode 24)
    ct_bc = K4_CIPHERTEXT[BC_START : BC_START + 11]
    ct_ene = K4_CIPHERTEXT[ENE_START : ENE_START + 13]
    fixed15_rows = []
    for a, conv, m in LEN_VARIANTS_15:
        lb = recover_word_len_idx(ct_bc, BC_WORD, a, conv, m) + 1
        le = recover_word_len_idx(ct_ene, ENE_WORD, a, conv, m) + 1
        fixed15_rows.append({
            "variant": f"{a}/{conv}/{m}",
            "max_bc": int(lb.max()),
            "max_ene": int(le.max()),
            "max_24": int(max(lb.max(), le.max())),
            "cnt15_24": int(np.sum(lb >= 15) + np.sum(le >= 15)),
            "cnt20_24": int(np.sum(lb >= 20) + np.sum(le >= 20)),
        })
    f15_min_bc = min(r["max_bc"] for r in fixed15_rows)
    f15_min_ene = min(r["max_ene"] for r in fixed15_rows)
    f15_min_24 = min(r["max_24"] for r in fixed15_rows)
    f15_min_c15 = min(r["cnt15_24"] for r in fixed15_rows)
    f15_min_c20 = min(r["cnt20_24"] for r in fixed15_rows)
    # Check whether per-block minima are attained by different modes
    bc_best_v = [r["variant"] for r in fixed15_rows if r["max_bc"] == f15_min_bc]
    ene_best_v = [r["variant"] for r in fixed15_rows if r["max_ene"] == f15_min_ene]
    both_best_v = [r["variant"] for r in fixed15_rows if r["max_24"] == f15_min_24]

    # 2. Exact 26-offset indicator displacement minima on K4 + 500 matched shuffles
    k4_26off = compute_26offset_minima(K4_CIPHERTEXT)
    rng = random.Random(0x32364F4646534554)
    k4_buf = list(K4_CIPHERTEXT)
    n_m24 = []
    n_c15 = []
    for _ in range(500):
        b = k4_buf.copy()
        rng.shuffle(b)
        r = compute_26offset_minima("".join(b))
        n_m24.append(r["min_max_24_single_mode_across_26offsets"])
        n_c15.append(r["min_cnt_ge15_single_mode_across_26offsets"])
    p_m24_le = (sum(1 for v in n_m24 if v <= k4_26off["min_max_24_single_mode_across_26offsets"]) + 1) / 501.0
    p_c15_le = (sum(1 for v in n_c15 if v <= k4_26off["min_cnt_ge15_single_mode_across_26offsets"]) + 1) / 501.0

    # 3. Exact 13+11 mask rates (BOTH fwd and rev orientations!) across all 4 eval books
    #    fwd mask: ENE at s+21..s+33, BC at s+63..s+73
    #    rev mask: BC at s+23..s+33, ENE at s+63..s+75
    per_work_exact: dict[str, Any] = {}
    for b in manifest["books"]:
        if b["split"] != "eval":
            continue
        bid = b["book_id"]
        body = strip_pg_boilerplate((CACHE_DIR / f"pg{b['pg_id']}.txt").read_text(encoding="utf-8", errors="replace"))
        lens = words_to_streams(tokenize_book(body, "norm_default"))["word_len"].astype(np.int32) + 1
        n_win = len(lens) - N_K4 + 1
        ori_stats = {}
        for ori, (bc_rel, ene_rel) in [("fwd", (63, 21)), ("rev", (23, 63))]:
            max_bc = np.maximum.reduce([lens[bc_rel + j : bc_rel + j + n_win] for j in range(11)])
            max_ene = np.maximum.reduce([lens[ene_rel + j : ene_rel + j + n_win] for j in range(13)])
            max_24 = np.maximum(max_bc, max_ene)
            c15 = np.zeros(n_win, dtype=np.int32)
            for j in range(11):
                c15 += (lens[bc_rel + j : bc_rel + j + n_win] >= 15)
            for j in range(13):
                c15 += (lens[ene_rel + j : ene_rel + j + n_win] >= 15)
            ori_stats[ori] = {
                "admissible_windows_denom": n_win,
                "count_max24_ge_f15_min(20)": int(np.sum(max_24 >= f15_min_24)),
                "rate_max24_ge_f15_min(20)": round(float(np.mean(max_24 >= f15_min_24)), 6),
                "count_max24_ge_26off_min": int(np.sum(max_24 >= k4_26off["min_max_24_single_mode_across_26offsets"])),
                "rate_max24_ge_26off_min": round(float(np.mean(max_24 >= k4_26off["min_max_24_single_mode_across_26offsets"])), 6),
                "count_c15_ge_f15_min(4)": int(np.sum(c15 >= f15_min_c15)),
                "count_c15_ge_26off_min": int(np.sum(c15 >= k4_26off["min_cnt_ge15_single_mode_across_26offsets"])),
                "rate_c15_ge_26off_min": round(float(np.mean(c15 >= k4_26off["min_cnt_ge15_single_mode_across_26offsets"])), 6),
            }
        per_work_exact[bid] = ori_stats

    out = {
        "fixed15_minima_separation": {
            "min_max_bc": f15_min_bc,
            "min_max_bc_attained_by": bc_best_v,
            "min_max_ene": f15_min_ene,
            "min_max_ene_attained_by": ene_best_v,
            "min_max_24_single_mode": f15_min_24,
            "min_max_24_attained_by": both_best_v,
            "min_cnt15_24_single_mode": f15_min_c15,
            "min_cnt20_24_single_mode": f15_min_c20,
        },
        "arbitrary_26offset_minima_on_k4": k4_26off,
        "arbitrary_26offset_null500": {
            "null_min_max24_mean": round(float(np.mean(n_m24)), 3),
            "null_min_max24_min": int(min(n_m24)),
            "p_k4_min_max24_le_null": round(p_m24_le, 4),
            "null_min_cnt15_mean": round(float(np.mean(n_c15)), 3),
            "p_k4_min_cnt15_le_null": round(p_c15_le, 4),
        },
        "exact_13plus11_mask_per_work_fwd_and_rev": per_work_exact,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[fixed15]", json.dumps(out["fixed15_minima_separation"], indent=2))
    print("[26offset-K4]", json.dumps(k4_26off, indent=2))
    print("[26offset-null500]", json.dumps(out["arbitrary_26offset_null500"], indent=2))
    print("[per-work-exact-mask]", json.dumps(per_work_exact, indent=2))


if __name__ == "__main__":
    main()
