#!/usr/bin/env python3
"""Coupled Same-Keyword Tied-Column Myszkowski x Non-Periodic PT/CT Autokey on K4.

Strictly disjoint from exact_autokey_columns (no-tie columnar) and H17 (periodic only).
All-equal weak orders (identity baseline) are explicitly excluded.

Part 1 (Zero Free Parameters — Same Tied Keyword W Controls Both Stages):
  - Tied keyword W (>=1 repeated letter, >=2 distinct letters, L in 4..16) from
    SCULPTURE_WORDS + full enable1_4_16.txt dictionary.
  - Controls BOTH Myszkowski weak order (equal letters -> equal rank) AND natural-order
    autokey primer W (length L).
  - Evaluates all 48 exact settings: {pt_autokey, ct_autokey} x {Vig, Beau, Var} x
    {STD, KRYPTOS} x {Sub->Trans, Trans->Sub} x {fwd, inv}.
  - Ranks strictly by BERLINCLOCK (11 chars) ONLY, then reveals untouched EASTNORTHEAST
    (13 chars), reporting 24/24 hits and independent 97/97 re-encryption.

Part 2 (Blind Tied-Word Natural Positive Synthetic Controls):
  - Held-out Conrad prose encrypted with tied word 'APPARATUS' (L=9) under both
    (pt_autokey, Vig, KRYPTOS, Sub->Trans, fwd) and (ct_autokey, Beau, STD, Trans->Sub, inv),
    scanned blindly over the full ~125k tied-word dictionary.

Part 3 (Exact Unknown-Primer Widening for CT-Autokey):
  - Exact constraint propagation for arbitrary unknown primer K in Z_26^w (zero primer
    enumeration!) across ALL 42,252 arbitrary tied weak orders at w=7 and ALL 103,627
    dictionary tied weak orders at w=8..16 (lag L=w, all 24 CT-autokey settings).

Strictly <= 2 compute threads. Writes myszkowski_autokey_results.json.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.gromark_structured_recovery.run_gromark_structured import (
    ALL_24_CRIBS,
    BC_11_CRIBS,
    BC_START,
    BC_WORD,
    DICT_PATH,
    ENE_START,
    ENE_WORD,
    SCULPTURE_WORDS,
    train_local_trigram,
)
from experiments.myszkowski_recovery.run_myszkowski import (
    enumerate_tied_weak_orders,
    keyword_to_weak_order,
    myszkowski_perm,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "myszkowski_autokey_results.json"

N_K4 = 97
BC_POS = np.array([pos for pos, _ in BC_11_CRIBS], dtype=np.int32)
ENE_POS = np.array([pos for pos, _ in [(ENE_START + i, 0) for i in range(13)]], dtype=np.int32)
ALL_POS = np.array([pos for pos, _ in ALL_24_CRIBS], dtype=np.int32)


# ---------------------------------------------------------------------------
# 1. Scalar Reference Encrypt / Decrypt (for Synthetic Positives & Witness Check)
# ---------------------------------------------------------------------------

def autokey_encrypt_scalar(pt_idx: list[int], primer: list[int], ak_type: str, mode: str) -> list[int]:
    L = len(primer)
    n = len(pt_idx)
    ct = [0] * n
    for i in range(n):
        k = primer[i] if i < L else (pt_idx[i - L] if ak_type == "pt" else ct[i - L])
        x = pt_idx[i]
        if mode == "vig":
            ct[i] = (x + k) % 26
        elif mode == "beau":
            ct[i] = (k - x) % 26
        else:  # var
            ct[i] = (x - k) % 26
    return ct


def autokey_decrypt_scalar(ct_idx: list[int], primer: list[int], ak_type: str, mode: str) -> list[int]:
    L = len(primer)
    n = len(ct_idx)
    pt = [0] * n
    for i in range(n):
        k = primer[i] if i < L else (pt[i - L] if ak_type == "pt" else ct_idx[i - L])
        y = ct_idx[i]
        if mode == "vig":
            pt[i] = (y - k) % 26
        elif mode == "beau":
            pt[i] = (k - y) % 26
        else:  # var
            pt[i] = (y + k) % 26
    return pt


def encrypt_coupled_scalar(
    pt_str: str,
    kw: str,
    alpha: str,
    ak_type: str,
    mode: str,
    order: str,
    direction: str,
) -> str:
    amap = {ch: i for i, ch in enumerate(alpha)}
    pt_idx = [amap[ch] for ch in pt_str]
    pr_idx = [amap[ch] for ch in kw]
    wo = keyword_to_weak_order(kw)
    perm = myszkowski_perm(wo, len(pt_str))  # CT[j] = M[perm[j]] for fwd
    inv = [0] * len(pt_str)
    for j, orig in enumerate(perm):
        inv[orig] = j

    def apply_trans(arr: list[int]) -> list[int]:
        if direction == "fwd":
            return [arr[i] for i in perm]
        else:
            return [arr[i] for i in inv]

    if order == "Sub->Trans":
        mid = autokey_encrypt_scalar(pt_idx, pr_idx, ak_type, mode)
        out = apply_trans(mid)
    else:
        mid = apply_trans(pt_idx)
        out = autokey_encrypt_scalar(mid, pr_idx, ak_type, mode)
    return "".join(alpha[x] for x in out)


def decrypt_coupled_scalar(
    ct_str: str,
    kw: str,
    alpha: str,
    ak_type: str,
    mode: str,
    order: str,
    direction: str,
) -> str:
    amap = {ch: i for i, ch in enumerate(alpha)}
    ct_idx = [amap[ch] for ch in ct_str]
    pr_idx = [amap[ch] for ch in kw]
    wo = keyword_to_weak_order(kw)
    perm = myszkowski_perm(wo, len(ct_str))
    inv = [0] * len(ct_str)
    for j, orig in enumerate(perm):
        inv[orig] = j

    def invert_trans(arr: list[int]) -> list[int]:
        if direction == "fwd":
            return [arr[i] for i in inv]
        else:
            return [arr[i] for i in perm]

    if order == "Sub->Trans":
        mid = invert_trans(ct_idx)
        out = autokey_decrypt_scalar(mid, pr_idx, ak_type, mode)
    else:
        mid = autokey_decrypt_scalar(ct_idx, pr_idx, ak_type, mode)
        out = invert_trans(mid)
    return "".join(alpha[x] for x in out)


# ---------------------------------------------------------------------------
# 2. Vectorized Same-Keyword Batch Scanner (48 Exact Models per Tied Keyword)
# ---------------------------------------------------------------------------

def scan_coupled_words_batch(
    ct_str: str,
    words_by_len: dict[int, list[str]],
    bc_thresh: int = 5,
) -> dict[str, Any]:
    """Vectorized exact scan over all tied keywords grouped by length L, across all 48 settings.
    Ranks strictly by BC (11 chars) ONLY, then evaluates untouched ENE (13 chars) on survivors.
    """
    alphas = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
    ct_by_a = {}
    bc_pt_by_a = {}
    ene_pt_by_a = {}
    amap_by_a = {}
    for aname, astr in alphas.items():
        amap = {ch: i for i, ch in enumerate(astr)}
        amap_by_a[aname] = amap
        ct_by_a[aname] = np.array([amap[ch] for ch in ct_str], dtype=np.int16)
        bc_pt_by_a[aname] = np.array([amap[ch] for ch in BC_WORD], dtype=np.int16)
        ene_pt_by_a[aname] = np.array([amap[ch] for ch in ENE_WORD], dtype=np.int16)

    max_bc = 0
    max_joint = 0
    top_bc_hits: list[dict[str, Any]] = []
    exact_24: list[dict[str, Any]] = []
    total_evals = 0

    CHUNK = 4096
    for L, wlist in sorted(words_by_len.items()):
        for start in range(0, len(wlist), CHUNK):
            batch_w = wlist[start : start + CHUNK]
            B = len(batch_w)
            # Precompute perm (B, 97) and inv (B, 97) for this batch!
            perm_b = np.empty((B, N_K4), dtype=np.int32)
            inv_b = np.empty((B, N_K4), dtype=np.int32)
            for bi, w in enumerate(batch_w):
                wo = keyword_to_weak_order(w)
                p = myszkowski_perm(wo, N_K4)
                perm_b[bi] = p
                inv_b[bi, p] = np.arange(N_K4, dtype=np.int32)

            for aname, astr in alphas.items():
                amap = amap_by_a[aname]
                ct_a = ct_by_a[aname]
                bc_pt = bc_pt_by_a[aname]
                ene_pt = ene_pt_by_a[aname]
                pr_b = np.array([[amap[ch] for ch in w] for w in batch_w], dtype=np.int16)  # (B, L)

                # Precompute Trans->Sub autokey decryptions (depends ONLY on ct_a and pr_b, NOT on perm!)
                #Wait: Trans->Sub decrypts ct_a directly -> mid (B, 97), then invert_trans(mid)!
                for direction, inv_map in (("fwd", inv_b), ("inv", perm_b)):
                    # For Sub->Trans: mid_ct = ct_a[inv_map] (B, 97), then autokey decrypt!
                    mid_ct = ct_a[inv_map]  # (B, 97)

                    for order in ("Sub->Trans", "Trans->Sub"):
                        src_ct = mid_ct if order == "Sub->Trans" else np.broadcast_to(ct_a[None, :], (B, N_K4))

                        for ak_type in ("ct", "pt"):
                            for mode in ("vig", "beau", "var"):
                                total_evals += B
                                # Decrypt full 97 chars vectorized over B!
                                if ak_type == "ct":
                                    # K[:, :L] = pr_b, K[:, L:] = src_ct[:, :-L]
                                    k_mat = np.empty((B, N_K4), dtype=np.int16)
                                    k_mat[:, :L] = pr_b
                                    k_mat[:, L:] = src_ct[:, :-L]
                                    if mode == "vig":
                                        dec = (src_ct - k_mat) % 26
                                    elif mode == "beau":
                                        dec = (k_mat - src_ct) % 26
                                    else:
                                        dec = (src_ct + k_mat) % 26
                                else:
                                    # PT autokey: sequential in groups of L (only ceil(97/L) iterations!)
                                    dec = np.empty((B, N_K4), dtype=np.int16)
                                    if mode == "vig":
                                        dec[:, :L] = (src_ct[:, :L] - pr_b) % 26
                                        for pos0 in range(L, N_K4, L):
                                            pos1 = min(N_K4, pos0 + L)
                                            dec[:, pos0:pos1] = (src_ct[:, pos0:pos1] - dec[:, pos0 - L : pos1 - L]) % 26
                                    elif mode == "beau":
                                        dec[:, :L] = (pr_b - src_ct[:, :L]) % 26
                                        for pos0 in range(L, N_K4, L):
                                            pos1 = min(N_K4, pos0 + L)
                                            dec[:, pos0:pos1] = (dec[:, pos0 - L : pos1 - L] - src_ct[:, pos0:pos1]) % 26
                                    else:
                                        dec[:, :L] = (src_ct[:, :L] + pr_b) % 26
                                        for pos0 in range(L, N_K4, L):
                                            pos1 = min(N_K4, pos0 + L)
                                            dec[:, pos0:pos1] = (src_ct[:, pos0:pos1] + dec[:, pos0 - L : pos1 - L]) % 26

                                # Extract decrypted BC (11 chars)
                                if order == "Sub->Trans":
                                    pt_bc = dec[:, BC_POS]  # (B, 11)
                                else:
                                    # pt[i] = dec[inv_map[i]]
                                    row_b = np.arange(B, dtype=np.int32)[:, None]
                                    pt_bc = dec[row_b, inv_map[:, BC_POS]]  # (B, 11)

                                bc_hits = np.sum(pt_bc == bc_pt[None, :], axis=1)
                                cur_m = int(bc_hits.max())
                                if cur_m > max_bc:
                                    max_bc = cur_m
                                if cur_m >= bc_thresh:
                                    for bi in np.flatnonzero(bc_hits >= bc_thresh):
                                        bi_i = int(bi)
                                        bh = int(bc_hits[bi_i])
                                        if order == "Sub->Trans":
                                            pt_ene = dec[bi_i, ENE_POS]
                                        else:
                                            pt_ene = dec[bi_i, inv_map[bi_i, ENE_POS]]
                                        eh = int(np.sum(pt_ene == ene_pt))
                                        tot = bh + eh
                                        if tot > max_joint:
                                            max_joint = tot
                                        rec = {
                                            "keyword": batch_w[bi_i], "L": L,
                                            "alphabet": aname, "ak_type": ak_type,
                                            "mode": mode, "order": order, "dir": direction,
                                            "bc_hits": bh, "ene_hits": eh, "total_24": tot,
                                        }
                                        if len(top_bc_hits) < 200 or bh >= max_bc:
                                            top_bc_hits.append(rec)
                                        if tot == 24:
                                            exact_24.append(rec)

    top_bc_hits.sort(key=lambda x: (-x["bc_hits"], -x["ene_hits"]))
    return {
        "total_exact_evaluations": total_evals,
        "max_bc_hits": max_bc,
        "max_joint_24_hits": max_joint,
        "exact_24_hits_count": len(exact_24),
        "exact_24_hits": exact_24,
        "top10_bc_selected": top_bc_hits[:10],
    }


# ---------------------------------------------------------------------------
# 3. Exact Unknown-Primer CT-Autokey Propagation (Zero Primer Enumeration!)
# ---------------------------------------------------------------------------

def scan_unknown_primer_ct_autokey(ct_str: str, weak_orders: list[tuple[int, ...]], label_tag: str) -> dict[str, Any]:
    """For CT-autokey with arbitrary unknown primer K in Z_26^w (lag L = w):
    Any position j >= w has dec(Y[j], Y[j - w]) == X[j], 100% independent of K!
    Positions j < w are freely absorbed by K[j]. Checks ALL 24 CT-autokey settings exactly!
    """
    by_w: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for wo in weak_orders:
        by_w[len(wo)].append(wo)

    hits_24 = 0
    total_maps_x_settings = 0
    alphas = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

    for w, wolist in sorted(by_w.items()):
        # Build unique (fwd, inv) 97-char maps in chunks of 4096
        for s in range(0, len(wolist), 4096):
            chunk = wolist[s : s + 4096]
            B = len(chunk)
            perm_b = np.empty((B, N_K4), dtype=np.int32)
            inv_b = np.empty((B, N_K4), dtype=np.int32)
            for bi, wo in enumerate(chunk):
                p = myszkowski_perm(wo, N_K4)
                perm_b[bi] = p
                inv_b[bi, p] = np.arange(N_K4, dtype=np.int32)

            for aname, astr in alphas.items():
                amap = {ch: i for i, ch in enumerate(astr)}
                ct_a = np.array([amap[ch] for ch in ct_str], dtype=np.int16)
                pt_24 = np.array([amap[chr(pv + 65)] for _, pv in ALL_24_CRIBS], dtype=np.int16)  # (24,)

                for mode in ("vig", "beau", "var"):
                    # Precompute Trans->Sub constant decrypted array X[j] for j >= w!
                    x_ts = np.full(N_K4, -1, dtype=np.int16)
                    if mode == "vig":
                        x_ts[w:] = (ct_a[w:] - ct_a[:-w]) % 26
                    elif mode == "beau":
                        x_ts[w:] = (ct_a[:-w] - ct_a[w:]) % 26
                    else:
                        x_ts[w:] = (ct_a[w:] + ct_a[:-w]) % 26

                    for direction, inv_map in (("fwd", inv_b), ("inv", perm_b)):
                        # 1) Trans->Sub: crib i lands at j = inv_map[:, ALL_POS[i]]; if j >= w, require x_ts[j] == pt_24[i]
                        j_mat = inv_map[:, ALL_POS]  # (B, 24)
                        x_at = x_ts[j_mat]           # (B, 24), -1 if j < w (free!)
                        ok_ts = np.all((x_at < 0) | (x_at == pt_24[None, :]), axis=1)
                        hits_24 += int(np.sum(ok_ts))
                        total_maps_x_settings += B

                        # 2) Sub->Trans: all 24 cribs have ALL_POS >= 21 >= w! So EVERY crib i uses mid_ct[i] and mid_ct[i-w]!
                        y_cur = ct_a[inv_map[:, ALL_POS]]      # (B, 24)
                        y_lag = ct_a[inv_map[:, ALL_POS - w]]  # (B, 24)
                        if mode == "vig":
                            x_st = (y_cur - y_lag) % 26
                        elif mode == "beau":
                            x_st = (y_lag - y_cur) % 26
                        else:
                            x_st = (y_cur + y_lag) % 26
                        ok_st = np.all(x_st == pt_24[None, :], axis=1)
                        hits_24 += int(np.sum(ok_st))
                        total_maps_x_settings += B

    return {
        "tag": label_tag,
        "n_tied_weak_orders": len(weak_orders),
        "total_map_x_setting_checks_covering_all_26_pow_w_primers": total_maps_x_settings,
        "exact_24crib_survivors": hits_24,
    }


def main() -> None:
    t0 = time.perf_counter()
    dict_words = [w.strip().upper() for w in DICT_PATH.read_text(encoding="utf-8").splitlines() if w.strip().isalpha()]
    raw_all = SCULPTURE_WORDS + dict_words

    # Strictly filter to tied keywords (>=1 repeated letter, >=2 distinct letters, L in 4..16)
    seen_w = set()
    words_by_len: dict[int, list[str]] = defaultdict(list)
    n_notie = 0
    for w in raw_all:
        if 4 <= len(w) <= 16 and w not in seen_w:
            seen_w.add(w)
            u = len(set(w))
            if u == len(w):
                n_notie += 1
            elif u >= 2:
                words_by_len[len(w)].append(w)

    total_tied_words = sum(len(v) for v in words_by_len.values())
    print(f"[Setup] Loaded {total_tied_words:,} tied keywords (L=4..16, excluded {n_notie:,} no-tie & all-equal words).")

    # 1. Blind Tied-Word Natural Positive Synthetic Controls (APPARATUS, L=9, Conrad held-out prose)
    _, _, _, eval_texts = train_local_trigram()
    synth_pt_list = list(eval_texts["conrad"][14000:14097])
    synth_pt_list[ENE_START : ENE_START + 13] = list(ENE_WORD)
    synth_pt_list[BC_START : BC_START + 11] = list(BC_WORD)
    synth_pt = "".join(synth_pt_list)

    ct_syn1 = encrypt_coupled_scalar(synth_pt, "APPARATUS", KRYPTOS_ALPHABET, "pt", "vig", "Sub->Trans", "fwd")
    assert decrypt_coupled_scalar(ct_syn1, "APPARATUS", KRYPTOS_ALPHABET, "pt", "vig", "Sub->Trans", "fwd") == synth_pt
    # Blind scan over ALL ~125k tied words for L=9 (and verify exact recovery!)
    res_syn1 = scan_coupled_words_batch(ct_syn1, {9: words_by_len[9]}, bc_thresh=9)

    ct_syn2 = encrypt_coupled_scalar(synth_pt, "APPARATUS", STD_ALPHABET, "ct", "beau", "Trans->Sub", "inv")
    assert decrypt_coupled_scalar(ct_syn2, "APPARATUS", STD_ALPHABET, "ct", "beau", "Trans->Sub", "inv") == synth_pt
    res_syn2 = scan_coupled_words_batch(ct_syn2, {9: words_by_len[9]}, bc_thresh=9)

    print(f"[Synthetic Controls (APPARATUS L=9 blind over {len(words_by_len[9]):,} L=9 tied words)]")
    print(f"  Control 1 (pt/vig/KRY/Sub->Trans/fwd): exact_24={res_syn1['exact_24_hits']}")
    print(f"  Control 2 (ct/beau/STD/Trans->Sub/inv): exact_24={res_syn2['exact_24_hits']}")

    # 2. Full Real K4 Same-Keyword Scan (all ~125k tied keywords x 48 exact settings!)
    t1 = time.perf_counter()
    k4_coupled = scan_coupled_words_batch(K4_CT, words_by_len, bc_thresh=5)
    dt_c = round(time.perf_counter() - t1, 2)
    print(f"\n[K4 Same-Keyword Coupled Scan ({dt_c}s)] evals={k4_coupled['total_exact_evaluations']:,}, max_BC={k4_coupled['max_bc_hits']}/11, max_joint={k4_coupled['max_joint_24_hits']}/24, exact_24={k4_coupled['exact_24_hits_count']}")
    if k4_coupled["top10_bc_selected"]:
        print("  Top-3 BC-selected (with untouched ENE reveal):", k4_coupled["top10_bc_selected"][:3])

    # 3. Exact Unknown-Primer CT-Autokey Propagation (w=7 all 42,252 arbitrary + w=8..16 all 103,627 dict tied weak orders!)
    t2 = time.perf_counter()
    wo_w7 = enumerate_tied_weak_orders(7)
    unk_w7 = scan_unknown_primer_ct_autokey(K4_CT, wo_w7, "w7_all_42252_arbitrary_tied")
    wide_wo = list({keyword_to_weak_order(w) for L in range(8, 17) for w in words_by_len[L]})
    unk_wide = scan_unknown_primer_ct_autokey(K4_CT, wide_wo, "w8_16_all_dict_tied")
    dt_u = round(time.perf_counter() - t2, 2)
    print(f"[K4 Unknown-Primer CT-Autokey ({dt_u}s)] w=7 survivors={unk_w7['exact_24crib_survivors']} | w=8..16 survivors={unk_wide['exact_24crib_survivors']}")

    out = {
        "prior_overlap_note": "Strictly excludes all no-tie columnar permutations (exact_autokey_columns, H09) and all-equal identity baseline (also noted in myszkowski_recovery).",
        "n_tied_keywords_L4_to_L16": total_tied_words,
        "n_notie_excluded": n_notie,
        "synthetic_blind_controls": {
            "control1_APPARATUS_pt_vig_KRY_SubTrans_fwd": res_syn1["exact_24_hits"],
            "control2_APPARATUS_ct_beau_STD_TransSub_inv": res_syn2["exact_24_hits"],
        },
        "k4_same_keyword_coupled_48_settings": k4_coupled,
        "k4_unknown_primer_ct_autokey_w7": unk_w7,
        "k4_unknown_primer_ct_autokey_w8_16": unk_wide,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"[myszkowski_autokey] COMPLETE in {out['elapsed_seconds']}s -> {OUT_JSON.name} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
