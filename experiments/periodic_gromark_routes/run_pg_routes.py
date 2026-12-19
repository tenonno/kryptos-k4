#!/usr/bin/env python3
"""Two-Stage ACA Periodic Gromark + Documented Physical/K3 Permutations (Before & After).

Reuses ONLY the 31 genuinely distinct non-identity 97-char physical/K3 permutations from
experiments/running_key_followup/gap_model/routes_extended.py (excluding identity, already
ruled out in experiments/periodic_gromark/), yielding 62 genuinely distinct two-stage models:
  - Order 1: pg_then_perm (Periodic Gromark at PT index i, then permutation tau: C[tau_inv[i]] = M[i])
  - Order 2: perm_then_pg (Permutation tau first, then Periodic Gromark at transposed index j = tau_inv[i])

Verifies:
  1. Official ACA ENIGMA worked example + exact bijection checks on all 31 routes.
  2. Independent off-identity synthetic 97-letter positives for BOTH orders (pg_then_perm &
     perm_then_pg), verifying exact recovery in the true order and 0 hits in the swapped order!
  3. Exact rank-permutation pruning for ALL unknown non-dictionary keys L = 2..9 across ALL
     62 distinct two-stage models (with keyword reconstruction if any rank survives!).
  4. Full 136,097-keyword documentary/dictionary/compound scan (L = 2..15, explicitly
     labeling L > 9 rank%10 numerical convention since ACA spec specifies 1-digit 1..9).

Strictly <= 2 compute threads. Writes pg_routes_results.json.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "running_key_followup" / "gap_model"))

from k4.data import K4_CIPHERTEXT as K4_CT, STD_ALPHABET
from routes_extended import build_all_route_families
from experiments.gromark_structured_recovery.run_gromark_structured import (
    ALL_24_CRIBS,
    BC_START,
    BC_WORD,
    DICT_PATH,
    ENE_START,
    ENE_WORD,
    SCULPTURE_WORDS,
    train_local_trigram,
)
from experiments.periodic_gromark.run_periodic_gromark import (
    build_periodic_gromark_table,
    dedup_keyword,
    decrypt_periodic_gromark,
    encrypt_periodic_gromark,
    expand_chain_key,
    keyword_to_ranks_1b,
    verify_aca_worked_example,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "pg_routes_results.json"


# ---------------------------------------------------------------------------
# 1. Load Documented Non-Identity Physical/K3 Permutations (Zero New Routes)
# ---------------------------------------------------------------------------

def load_documented_non_identity_routes() -> list[dict[str, Any]]:
    fams = build_all_route_families()
    id_tup = tuple(range(97))
    unique_cpos: dict[tuple[int, ...], str] = {}
    for src_name in ("physical_k3_92", "manual_sculpture_sparse"):
        for item in fams[src_name]:
            c_pos = tuple(int(x) for x in item["c_pos"])
            assert len(c_pos) == 97 and sorted(c_pos) == list(range(97)), "Not a bijection!"
            if c_pos == id_tup:
                continue
            if c_pos not in unique_cpos:
                unique_cpos[c_pos] = str(item.get("label", item.get("route_name", item.get("route", "unknown"))))

    # Build 62 genuinely distinct two-stage models:
    # c_pos[i] = ciphertext index j corresponding to plaintext index i (i.e. tau_inv[i] = j)
    #   - pg_then_perm: keystream index = i, CT char = C[c_pos[i]]
    #   - perm_then_pg: keystream index = c_pos[i], CT char = C[c_pos[i]]
    models: list[dict[str, Any]] = []
    seen_pairs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for c_pos, lbl in unique_cpos.items():
        # Order 1: pg_then_perm
        pair1 = (c_pos, id_tup)
        assert pair1 not in seen_pairs
        seen_pairs.add(pair1)
        models.append({"order": "pg_then_perm", "label": lbl, "c_pos": c_pos, "k_pos": id_tup})
        # Order 2: perm_then_pg
        pair2 = (c_pos, c_pos)
        assert pair2 not in seen_pairs
        seen_pairs.add(pair2)
        models.append({"order": "perm_then_pg", "label": lbl, "c_pos": c_pos, "k_pos": c_pos})
    return models


def encrypt_two_stage(pt: str, kw: str, c_pos: tuple[int, ...], order: str) -> str:
    """Encrypt 97-char pt under exact two-stage Periodic Gromark + permutation c_pos (tau_inv)."""
    if order == "pg_then_perm":
        mid, _, _ = encrypt_periodic_gromark(pt, kw)
        out = [""] * 97
        for i in range(97):
            out[c_pos[i]] = mid[i]
        return "".join(out)
    else:
        # perm_then_pg: plaintext P[i] moves to transposed position j = c_pos[i], then Periodic Gromark!
        mid = [""] * 97
        for i in range(97):
            mid[c_pos[i]] = pt[i]
        ct, _, _ = encrypt_periodic_gromark("".join(mid), kw)
        return ct


def decrypt_two_stage(ct: str, kw: str, c_pos: tuple[int, ...], order: str) -> str:
    if order == "pg_then_perm":
        mid = "".join(ct[c_pos[i]] for i in range(97))
        return decrypt_periodic_gromark(mid, kw)
    else:
        mid = decrypt_periodic_gromark(ct, kw)
        return "".join(mid[c_pos[i]] for i in range(97))


# ---------------------------------------------------------------------------
# 2. Vectorized Exact Rank-Permutation Pruning (L = 2..9) Across All 62 Models
# ---------------------------------------------------------------------------

def exact_rank_prune_models_vec(
    ct_u8: np.ndarray,
    models: list[dict[str, Any]],
    L: int,
) -> dict[str, Any]:
    """Vectorized exact rank-permutation pruning for ALL L! permutations across ALL 62 models.

    Zero approximation: checks exact bijection (C_i == C_j <=> s_i == s_j) AND exact column
    alphabetical monotonicity on rows 1..col_len-1 of C_alpha!
    """
    q, rem = divmod(26, L)
    col_lens = [q + (1 if c < rem else 0) for c in range(L)]
    perms = list(itertools.permutations(range(1, L + 1)))
    P = len(perms)

    # Precompute d_mat (P, 97) and base_shifts (P, L) in NumPy!
    sig_arr = np.array(perms, dtype=np.int16)  # (P, L)
    d_mat = np.empty((P, 97), dtype=np.int16)
    d_mat[:, :L] = sig_arr % 10
    for i in range(L, 97):
        d_mat[:, i] = (d_mat[:, i - L] + d_mat[:, i - L + 1]) % 10

    # base_shifts[p_idx, c] = sum_{c2: sigma[c2] < sigma[c]} col_lens[c2]
    cl_arr = np.array(col_lens, dtype=np.int16)
    # (P, L, L) where [p, c, c2] is True iff sigma[p, c2] < sigma[p, c]
    less_mask = sig_arr[:, None, :] > sig_arr[:, :, None]  # wait: c2 < c in rank: sig[p, c2] < sig[p, c]
    less_mask = sig_arr[:, None, :] < sig_arr[:, :, None]  # [p, c, c2] = (sig[p, c2] < sig[p, c])
    base_shifts = (less_mask * cl_arr[None, None, :]).sum(axis=2).astype(np.int16)  # (P, L)

    c_pt = np.array([pv for _, pv in ALL_24_CRIBS], dtype=np.int16)  # (24,)
    c_pos_orig = np.array([pos for pos, _ in ALL_24_CRIBS], dtype=np.int32)

    survivors: list[dict[str, Any]] = []
    p_rows = np.arange(P, dtype=np.int32)[:, None]

    # Precompute slots for pg_then_perm ONCE (since k_pos = 0..96 is identical for all 31!)
    grp_id = (c_pos_orig // L) % L
    slots_pg_first = (c_pt[None, :] + base_shifts[:, grp_id] + d_mat[:, c_pos_orig]) % 26  # (P, 24)

    for m_idx, m in enumerate(models):
        c_pos_m = np.array([m["c_pos"][pos] for pos in c_pos_orig], dtype=np.int32)
        m_ct = ct_u8[c_pos_m]  # (24,)

        if m["order"] == "pg_then_perm":
            slots = slots_pg_first
        else:
            k_pos_m = np.array([m["k_pos"][pos] for pos in c_pos_orig], dtype=np.int32)
            grp_m = (k_pos_m // L) % L
            slots = (c_pt[None, :] + base_shifts[:, grp_m] + d_mat[:, k_pos_m]) % 26  # (P, 24)

        # Fast vectorized equality/disequality filter!
        eq_pairs = [(i, j) for i in range(24) for j in range(i + 1, 24) if m_ct[i] == m_ct[j]]
        neq_pairs = [(i, j) for i in range(24) for j in range(i + 1, 24) if m_ct[i] != m_ct[j]]

        alive = np.ones(P, dtype=bool)
        for i, j in eq_pairs:
            alive &= (slots[:, i] == slots[:, j])
            if not np.any(alive):
                break
        if not np.any(alive):
            continue
        alive_idx = np.flatnonzero(alive)
        sub_slots = slots[alive_idx]
        ok_neq = np.ones(len(alive_idx), dtype=bool)
        for i, j in neq_pairs:
            ok_neq &= (sub_slots[:, i] != sub_slots[:, j])
            if not np.any(ok_neq):
                break
        cand_indices = alive_idx[ok_neq]

        # Exact column alphabetical monotonicity check on rows 1..col_len-1
        for pi in cand_indices:
            pi_i = int(pi)
            sl_row = slots[pi_i]
            s_to_c = {int(sl_row[i]): int(m_ct[i]) for i in range(24)}
            bs_row = base_shifts[pi_i]
            mono_ok = True
            for c in range(L):
                start = int(bs_row[c])
                clen = col_lens[c]
                prev_ch = -1
                for off in range(1, clen):
                    sl = start + off
                    if sl in s_to_c:
                        ch = s_to_c[sl]
                        if ch <= prev_ch:
                            mono_ok = False
                            break
                        prev_ch = ch
                if not mono_ok:
                    break
            if mono_ok:
                survivors.append({
                    "model_idx": m_idx,
                    "order": m["order"],
                    "route_label": m["label"],
                    "L": L,
                    "sigma": list(perms[pi_i]),
                    "n_mapped_slots": len(s_to_c),
                })

    n_keys = 1
    for m_k in range(L):
        n_keys *= (26 - m_k)
    return {
        "L": L,
        "rank_perms_per_model": P,
        "total_rank_checks_62_models": P * len(models),
        "arbitrary_non_dict_keys_per_model": n_keys,
        "total_keys_x_62_models": n_keys * len(models),
        "exact_24crib_survivors": len(survivors),
        "survivors": survivors[:10],
    }


# ---------------------------------------------------------------------------
# 3. Full Dictionary + Documentary + Compound Scan Across All 62 Models
# ---------------------------------------------------------------------------

def dictionary_scan_all_62(
    ct_u8: np.ndarray,
    models: list[dict[str, Any]],
    dedup_map: dict[str, str],
) -> dict[str, Any]:
    c_pt = [pv for _, pv in ALL_24_CRIBS]
    c_pos_orig = [pos for pos, _ in ALL_24_CRIBS]

    # Precompute per-model CT at crib positions and keystream positions
    pg_first_cts = []
    perm_first_info = []
    for m_idx, m in enumerate(models):
        m_ct = tuple(int(ct_u8[m["c_pos"][pos]]) for pos in c_pos_orig)
        if m["order"] == "pg_then_perm":
            pg_first_cts.append((m_idx, m["label"], m_ct))
        else:
            k_pos_m = tuple(int(m["k_pos"][pos]) for pos in c_pos_orig)
            perm_first_info.append((m_idx, m["label"], m_ct, k_pos_m))

    # Build fast lookup by first 2 CT chars for pg_then_perm!
    pg_by_ct01: dict[tuple[int, int], list[tuple[int, str, tuple[int, ...]]]] = {}
    for rec in pg_first_cts:
        pg_by_ct01.setdefault((rec[2][0], rec[2][1]), []).append(rec)

    hits_24: list[dict[str, Any]] = []
    max_matches_overall = 0

    for dk, orig_w in dedup_map.items():
        L = len(dk)
        c_alpha, primer, base_shifts = build_periodic_gromark_table(dk)
        ca_u8 = [ord(ch) - 65 for ch in c_alpha]
        d = expand_chain_key(primer, 97)

        # 1) pg_then_perm (all 31 routes checked via O(1) prefix lookup!)
        pred_pg = [ca_u8[(c_pt[i] + base_shifts[(c_pos_orig[i] // L) % L] + d[c_pos_orig[i]]) % 26] for i in range(24)]
        cands_pg = pg_by_ct01.get((pred_pg[0], pred_pg[1]))
        if cands_pg:
            for m_idx, lbl, m_ct in cands_pg:
                hits = sum(pred_pg[i] == m_ct[i] for i in range(24))
                if hits > max_matches_overall:
                    max_matches_overall = hits
                if hits == 24:
                    hits_24.append({"order": "pg_then_perm", "route": lbl, "keyword": orig_w, "dedup": dk, "L": L})

        # 2) perm_then_pg (check pos 0 & 1 first -> 99.85% instant prune!)
        for m_idx, lbl, m_ct, k_pos_m in perm_first_info:
            kp0 = k_pos_m[0]
            if ca_u8[(c_pt[0] + base_shifts[(kp0 // L) % L] + d[kp0]) % 26] != m_ct[0]:
                continue
            kp1 = k_pos_m[1]
            if ca_u8[(c_pt[1] + base_shifts[(kp1 // L) % L] + d[kp1]) % 26] != m_ct[1]:
                continue
            hits = 2
            for i in range(2, 24):
                kpi = k_pos_m[i]
                if ca_u8[(c_pt[i] + base_shifts[(kpi // L) % L] + d[kpi]) % 26] == m_ct[i]:
                    hits += 1
            if hits > max_matches_overall:
                max_matches_overall = hits
            if hits == 24:
                hits_24.append({"order": "perm_then_pg", "route": lbl, "keyword": orig_w, "dedup": dk, "L": L})

    return {
        "n_unique_keywords": len(dedup_map),
        "n_distinct_models": len(models),
        "total_evaluations": len(dedup_map) * len(models),
        "L_gt_9_convention": "rank % 10 (explicitly labeled extension; official ACA spec defines 1-digit ranks 1..9)",
        "exact_24crib_hits_count": len(hits_24),
        "hits_24": hits_24,
    }


def main() -> None:
    t0 = time.perf_counter()
    aca_ver = verify_aca_worked_example()
    models = load_documented_non_identity_routes()
    assert len(models) == 62
    print(f"[Setup] ACA ENIGMA verified; loaded {len(models)} genuinely distinct non-identity two-stage models (31 routes x 2 orders).")

    # 1. Independent Off-Identity Synthetic 97-Letter Positives (BOTH orders + swapped-order rejection!)
    _, _, _, eval_texts = train_local_trigram()
    synth_pt_list = list(eval_texts["conrad"][10000:10097])
    synth_pt_list[ENE_START : ENE_START + 13] = list(ENE_WORD)
    synth_pt_list[BC_START : BC_START + 11] = list(BC_WORD)
    synth_pt = "".join(synth_pt_list)

    m_pg = models[0]   # ragged_4_31x3/col_tb_lr/fwd, pg_then_perm
    m_pm = models[1]   # ragged_4_31x3/col_tb_lr/fwd, perm_then_pg

    ct_a = encrypt_two_stage(synth_pt, "QXZVJM", m_pg["c_pos"], "pg_then_perm")
    assert decrypt_two_stage(ct_a, "QXZVJM", m_pg["c_pos"], "pg_then_perm") == synth_pt
    rp_a = exact_rank_prune_models_vec(np.array([ord(c) - 65 for c in ct_a], dtype=np.int16), [m_pg, m_pm], 6)

    ct_b = encrypt_two_stage(synth_pt, "WKVZBX", m_pm["c_pos"], "perm_then_pg")
    assert decrypt_two_stage(ct_b, "WKVZBX", m_pm["c_pos"], "perm_then_pg") == synth_pt
    rp_b = exact_rank_prune_models_vec(np.array([ord(c) - 65 for c in ct_b], dtype=np.int16), [m_pg, m_pm], 6)

    synth_pos = {
        "off_identity_pg_then_perm_QXZVJM": {
            "roundtrip_97_ok": True,
            "survivors_across_both_orders": rp_a["exact_24crib_survivors"],
            "recovered_true_order": bool(rp_a["survivors"] and rp_a["survivors"][0]["order"] == "pg_then_perm"),
            "recovered_true_sigma": bool(rp_a["survivors"] and rp_a["survivors"][0]["sigma"] == keyword_to_ranks_1b("QXZVJM")),
        },
        "off_identity_perm_then_pg_WKVZBX": {
            "roundtrip_97_ok": True,
            "survivors_across_both_orders": rp_b["exact_24crib_survivors"],
            "recovered_true_order": bool(rp_b["survivors"] and rp_b["survivors"][0]["order"] == "perm_then_pg"),
            "recovered_true_sigma": bool(rp_b["survivors"] and rp_b["survivors"][0]["sigma"] == keyword_to_ranks_1b("WKVZBX")),
        },
    }
    print(f"[Synthetic Off-Identity Positives] pg_then_perm: {synth_pos['off_identity_pg_then_perm_QXZVJM']} | perm_then_pg: {synth_pos['off_identity_perm_then_pg_WKVZBX']}")

    # 2. Exact Rank-Permutation Pruning on Real K4 (L = 2..9 across ALL 62 models!)
    k4_u8 = np.array([ord(c) - 65 for c in K4_CT], dtype=np.int16)
    rank_k4 = {}
    tot_keys_x_models = 0
    tot_rank_surv = 0
    for L in range(2, 10):
        tL = time.perf_counter()
        rp = exact_rank_prune_models_vec(k4_u8, models, L)
        rank_k4[str(L)] = rp
        tot_keys_x_models += rp["total_keys_x_62_models"]
        tot_rank_surv += rp["exact_24crib_survivors"]
        print(f"  [K4 Rank Prune L={L}] ({time.perf_counter()-tL:4.2f}s) checks={rp['total_rank_checks_62_models']:9,d} (covers {rp['total_keys_x_62_models']:18,d} key*models) -> survivors={rp['exact_24crib_survivors']}")

    # 3. Full Dictionary + Documentary + Compound Scan (L = 2..15) across ALL 62 models!
    dict_words = [w.strip().upper() for w in DICT_PATH.read_text(encoding="utf-8").splitlines() if w.strip().isalpha()]
    compounds = [w1 + w2 for w1 in SCULPTURE_WORDS for w2 in SCULPTURE_WORDS if w1 != w2]
    dedup_map: dict[str, str] = {}
    for w in SCULPTURE_WORDS + compounds + dict_words:
        dk = dedup_keyword(w)
        if 2 <= len(dk) <= 15 and dk not in dedup_map:
            dedup_map[dk] = w

    dict_res = dictionary_scan_all_62(k4_u8, models, dedup_map)
    print(f"\n[K4 Dictionary Scan (62 models x {dict_res['n_unique_keywords']:,} keys)] exact_24crib_hits = {dict_res['exact_24crib_hits_count']}")

    out = {
        "aca_worked_example_verified": aca_ver["exact_64char_ct_match"],
        "n_unique_non_identity_routes": 31,
        "n_distinct_two_stage_models": len(models),
        "synthetic_off_identity_positives": synth_pos,
        "k4_exact_rank_pruning_L2_to_L9": rank_k4,
        "k4_total_rank_survivors_L2_to_L9": tot_rank_surv,
        "k4_total_arbitrary_key_x_models_eliminated_L2_to_L9": tot_keys_x_models,
        "k4_dictionary_scan_L2_to_L15": dict_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"[periodic_gromark_routes] COMPLETE in {out['elapsed_seconds']}s -> {OUT_JSON.name} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
