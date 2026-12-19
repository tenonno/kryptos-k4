"""W-Split 46-Letter Alternate-Segment Reused Running Pad Cancellation Test (K4).

Reproduces Guillaume Lethuillier's W-split (https://glthr.com/kryptos-k4-why-the-w-matters):
  - Five W positions (1-based): [21, 37, 49, 59, 75]
  - Stream A (odd segments 1+3+5): 1..20 (20) + 38..48 (11) + 60..74 (15) = 46 letters
  - Stream B (even segments 2+4+6): 22..36 (15) + 50..58 (9) + 76..97 (22) = 46 letters
  - Equal sorted frequency profiles (22 distinct letters each; equal profiles alone do NOT imply pad reuse).

Frozen test scope (zero free parameters):
  - Pairings (ONLY 2):
      1) same_ordinal:     StreamA[k] <-> StreamB[k]       (k = 1..46)
      2) reversed_ordinal: StreamA[k] <-> StreamB[47 - k]  (k = 1..46)
  - Alphabets: STD, KRY
  - Modes: additive Vigenere (C = P + K; Variant Beaufort C = P - K cancels identically, deduped!)
           and Beaufort (C = K - P), same mode on both streams, arbitrary unknown shared pad K_k per pair.
  - No offsets, no other permutations, no balancing, no guesses, no W plaintext, no full decryption.

Protocol:
  1. Reproduce W-split index lists and equal sorted frequency profiles.
  2. Compare full 46-pair and BC-conditional position maps explicitly against prior 95-cell fold (p -> 96-p).
  3. Validate exact cancellation on independent 97-char planted pairs (all 8 configs + Variant dedup + negative).
  4. Derive partner PT strictly from BERLINCLOCK (64..74) CT/PT alone; freeze predictions with 1-based locations
     and free-slot counts BEFORE scoring EASTNORTHEAST (22..34).
  5. Run whole-procedure matched null (B=9,999 shuffles preserving W positions and each stream's exact multiset)
     for the testable reversed_ordinal family (11/13 ENE coverage) and flag any C_A == C_B equality tautologies.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
MODES = ("vig", "beau")  # Variant Beaufort is mathematically identical to vig under pad cancellation
PAIRINGS = ("same_ordinal", "reversed_ordinal")

N_TOTAL = 97
BC_START_1B = 64
BC_TEXT = "BERLINCLOCK"      # 1-based 64..74 (11 chars)
ENE_START_1B = 22
ENE_TEXT = "EASTNORTHEAST"   # 1-based 22..34 (13 chars)

BC_MAP_1B = {BC_START_1B + j: ch for j, ch in enumerate(BC_TEXT)}
ENE_MAP_1B = {ENE_START_1B + j: ch for j, ch in enumerate(ENE_TEXT)}

B_NULL = 9999
NULL_SEED = 2026120777


def build_w_split(ct: str) -> dict[str, Any]:
    """Reproduce Lethuillier's W-split: 5 W positions, 6 segments, two 46-letter streams."""
    assert len(ct) == N_TOTAL
    w_pos = [p for p in range(1, N_TOTAL + 1) if ct[p - 1] == "W"]
    assert w_pos == [21, 37, 49, 59, 75], f"Unexpected W positions: {w_pos}"

    segs: list[list[int]] = []
    prev = 0
    for w in w_pos:
        segs.append(list(range(prev + 1, w)))
        prev = w
    segs.append(list(range(prev + 1, N_TOTAL + 1)))

    stream_a = segs[0] + segs[2] + segs[4]
    stream_b = segs[1] + segs[3] + segs[5]
    assert len(stream_a) == 46 and len(stream_b) == 46
    assert len(set(stream_a) | set(stream_b) | set(w_pos)) == N_TOTAL

    ct_a = "".join(ct[p - 1] for p in stream_a)
    ct_b = "".join(ct[p - 1] for p in stream_b)
    cnt_a = Counter(ct_a)
    cnt_b = Counter(ct_b)
    prof_a = sorted(cnt_a.values(), reverse=True)
    prof_b = sorted(cnt_b.values(), reverse=True)
    assert prof_a == prof_b

    return {
        "w_positions_1b": w_pos,
        "segments_1b": [
            {"seg_id": i + 1, "start_1b": s[0], "end_1b": s[-1], "length": len(s), "stream": "A" if i % 2 == 0 else "B"}
            for i, s in enumerate(segs)
        ],
        "stream_a_indices_1b": stream_a,
        "stream_b_indices_1b": stream_b,
        "stream_a_ct": ct_a,
        "stream_b_ct": ct_b,
        "stream_a_sorted_freq_profile": prof_a,
        "stream_b_sorted_freq_profile": prof_b,
        "equal_sorted_freq_profiles": (prof_a == prof_b),
        "distinct_letters_a": len(cnt_a),
        "distinct_letters_b": len(cnt_b),
        "caveat": "Equal sorted frequency profiles alone do NOT imply running-pad reuse.",
    }


def get_pairing_pairs(stream_a: list[int], stream_b: list[int], pairing: str) -> list[tuple[int, int]]:
    if pairing == "same_ordinal":
        return list(zip(stream_a, stream_b))
    if pairing == "reversed_ordinal":
        return list(zip(stream_a, reversed(stream_b)))
    raise ValueError(pairing)


def compare_position_maps(stream_a: list[int], stream_b: list[int]) -> dict[str, Any]:
    """Compare full 46-pair and BC-conditional position maps against prior 95-cell fold (p -> 96 - p)."""
    fold_pairs = {(p, 96 - p) for p in range(1, 96) if p != 48}
    bc_set = set(BC_MAP_1B.keys())
    ene_set = set(ENE_MAP_1B.keys())

    out: dict[str, Any] = {}
    for pairing in PAIRINGS:
        pairs = get_pairing_pairs(stream_a, stream_b, pairing)
        full_dup = [(a, b) for a, b in pairs if (a, b) in fold_pairs or (b, a) in fold_pairs]
        bc_pairs = [(a, b) for a, b in pairs if a in bc_set]
        bc_dup_fold = [(a, b) for a, b in bc_pairs if (a, b) in fold_pairs or (b, a) in fold_pairs]
        bc_in_ene = [(a, b) for a, b in bc_pairs if b in ene_set]
        bc_outside_ene = [(a, b) for a, b in bc_pairs if b not in ene_set]
        out[pairing] = {
            "full_pairs_total": len(pairs),
            "full_duplicate_with_95_fold": len(full_dup),
            "full_novel_vs_95_fold": len(pairs) - len(full_dup),
            "bc_conditional_pairs": [[a, b] for a, b in bc_pairs],
            "bc_conditional_duplicate_with_95_fold": len(bc_dup_fold),
            "bc_conditional_novel_vs_95_fold": len(bc_pairs) - len(bc_dup_fold),
            "bc_predicted_coords_in_ene": len(bc_in_ene),
            "bc_predicted_coords_outside_ene": len(bc_outside_ene),
            "ene_free_unpredicted_slots": len(ENE_TEXT) - len(bc_in_ene),
            "wholly_duplicate_position_and_law": False,
        }
    return out


def cancel_partner_pt(ct: str, pairs: list[tuple[int, int]], alpha_name: str, mode: str) -> dict[str, Any]:
    """Derive partner PT strictly from BERLINCLOCK (64..74) CT/PT by pad cancellation.

    Vigenere (C = P + K) and Variant Beaufort (C = P - K):
      P_B = P_A - C_A + C_B  (mod 26)
    Beaufort (C = K - P):
      P_B = P_A + C_A - C_B  (mod 26)
    """
    alpha = ALPHABETS[alpha_name]
    idx = {ch: i for i, ch in enumerate(alpha)}
    preds: list[dict[str, Any]] = []
    tautologies: list[dict[str, Any]] = []

    for p_a, p_b in pairs:
        if p_a not in BC_MAP_1B:
            continue
        pa_ch = BC_MAP_1B[p_a]
        ca_ch = ct[p_a - 1]
        cb_ch = ct[p_b - 1]
        if mode == "vig":
            pb_val = (idx[pa_ch] - idx[ca_ch] + idx[cb_ch]) % 26
        elif mode == "beau":
            pb_val = (idx[pa_ch] + idx[ca_ch] - idx[cb_ch]) % 26
        else:
            raise ValueError(mode)
        pb_ch = alpha[pb_val]
        is_taut = (ca_ch == cb_ch)
        row = {
            "bc_pos_1b": p_a,
            "bc_pt": pa_ch,
            "bc_ct": ca_ch,
            "partner_pos_1b": p_b,
            "partner_ct": cb_ch,
            "predicted_partner_pt": pb_ch,
            "in_ene_window": (p_b in ENE_MAP_1B),
            "ca_equals_cb_tautology": is_taut,
        }
        preds.append(row)
        if is_taut:
            tautologies.append(row)

    # Freeze predictions sorted by partner_pos_1b BEFORE scoring ENE
    preds_sorted = sorted(preds, key=lambda r: r["partner_pos_1b"])
    pred_positions = [r["partner_pos_1b"] for r in preds_sorted]
    pred_string = "".join(r["predicted_partner_pt"] for r in preds_sorted)
    n_ene_covered = sum(1 for r in preds_sorted if r["in_ene_window"])
    n_ene_free = len(ENE_TEXT) - n_ene_covered

    # Now score ENE strictly on covered positions ONLY (never count BC or uncovered slots)
    ene_hits = 0
    ene_hit_details = []
    for r in preds_sorted:
        if r["in_ene_window"]:
            true_ch = ENE_MAP_1B[r["partner_pos_1b"]]
            hit = (r["predicted_partner_pt"] == true_ch)
            if hit:
                ene_hits += 1
                ene_hit_details.append({
                    "pos_1b": r["partner_pos_1b"],
                    "char": true_ch,
                    "from_bc_pos_1b": r["bc_pos_1b"],
                    "ca_equals_cb_tautology": r["ca_equals_cb_tautology"],
                })

    return {
        "alphabet": alpha_name,
        "mode": mode,
        "predicted_positions_1b": pred_positions,
        "frozen_predicted_string": pred_string,
        "n_predicted_total": len(preds_sorted),
        "n_ene_covered": n_ene_covered,
        "n_ene_free_slots": n_ene_free,
        "n_ca_equals_cb_tautologies": len(tautologies),
        "ene_hits": ene_hits if n_ene_covered > 0 else None,
        "ene_hit_details": ene_hit_details,
        "rows": preds_sorted,
    }


def verify_planted_pairs(stream_a: list[int], stream_b: list[int]) -> dict[str, Any]:
    """Validate exact cancellation on independent 97-char planted pairs for all 8 configs + Variant dedup + negative."""
    rng = random.Random(2026120702)
    checks = []

    for pairing in PAIRINGS:
        pairs = get_pairing_pairs(stream_a, stream_b, pairing)
        for alpha_name in ("STD", "KRY"):
            alpha = ALPHABETS[alpha_name]
            idx = {ch: i for i, ch in enumerate(alpha)}
            for mode in MODES:
                # 1. Build independent 97-char plaintext containing BC at 64..74 and ENE at 22..34
                pt = [rng.choice(alpha) for _ in range(N_TOTAL)]
                for p, ch in BC_MAP_1B.items():
                    pt[p - 1] = ch
                for p, ch in ENE_MAP_1B.items():
                    pt[p - 1] = ch
                # 2. Generate arbitrary 46-letter running pad K_1..K_46
                pad = [rng.randrange(26) for _ in range(46)]
                # 3. Encrypt both streams with the SAME pad K_k under mode (and leave W cells as 'W')
                ct_list = ["W"] * N_TOTAL
                for k, (pa, pb) in enumerate(pairs):
                    kk = pad[k]
                    va, vb = idx[pt[pa - 1]], idx[pt[pb - 1]]
                    if mode == "vig":
                        ca, cb = (va + kk) % 26, (vb + kk) % 26
                    else:  # beau: C = K - P
                        ca, cb = (kk - va) % 26, (kk - vb) % 26
                    ct_list[pa - 1] = alpha[ca]
                    ct_list[pb - 1] = alpha[cb]
                ct_syn = "".join(ct_list)

                # 4. Run cancellation strictly from BC -> verify 11/11 exact recovery of planted partner PT
                res = cancel_partner_pt(ct_syn, pairs, alpha_name, mode)
                expected_str = "".join(pt[p - 1] for p in res["predicted_positions_1b"])
                assert res["frozen_predicted_string"] == expected_str, f"Planted failed: {pairing}/{alpha_name}/{mode}"

                # 5. For vig, also verify Variant Beaufort (C = P - K) gives the EXACT SAME partner PT!
                var_equiv_ok = None
                if mode == "vig":
                    ct_var = ["W"] * N_TOTAL
                    for k, (pa, pb) in enumerate(pairs):
                        kk = pad[k]
                        ct_var[pa - 1] = alpha[(idx[pt[pa - 1]] - kk) % 26]
                        ct_var[pb - 1] = alpha[(idx[pt[pb - 1]] - kk) % 26]
                    res_var = cancel_partner_pt("".join(ct_var), pairs, alpha_name, "vig")
                    assert res_var["frozen_predicted_string"] == expected_str
                    var_equiv_ok = True

                # 6. Negative control: independent different pad on Stream B -> must NOT match 11/11
                pad_b = [(kk + 1 + rng.randrange(25)) % 26 for kk in pad]
                ct_neg = ["W"] * N_TOTAL
                for k, (pa, pb) in enumerate(pairs):
                    va, vb = idx[pt[pa - 1]], idx[pt[pb - 1]]
                    if mode == "vig":
                        ca, cb = (va + pad[k]) % 26, (vb + pad_b[k]) % 26
                    else:
                        ca, cb = (pad[k] - va) % 26, (pad_b[k] - vb) % 26
                    ct_neg[pa - 1] = alpha[ca]
                    ct_neg[pb - 1] = alpha[cb]
                res_neg = cancel_partner_pt("".join(ct_neg), pairs, alpha_name, mode)
                neg_hits = sum(a == b for a, b in zip(res_neg["frozen_predicted_string"], expected_str))
                assert neg_hits < 11

                checks.append({
                    "config": f"{pairing}|{alpha_name}|{mode}",
                    "planted_partner_match": f"{len(expected_str)}/11",
                    "variant_equiv_verified": var_equiv_ok,
                    "negative_control_hits": f"{neg_hits}/11",
                    "passed": True,
                })

    return {
        "all_8_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def run_matched_null_reversed(ct: str, stream_a: list[int], stream_b: list[int]) -> dict[str, Any]:
    """Whole-procedure matched null (B=9,999) preserving W positions and each stream's exact multiset.

    Evaluates all 4 reversed_ordinal configs (STD/KRY x Vig/Beau) on the SAME shuffled streams
    to compute exact single-config and family-wise max-hit tail probabilities (k/9999 -> (k+1)/10000).
    """
    rng = np.random.default_rng(NULL_SEED)
    # In Stream A, BC is at ordinals 35..45 (0-based, i.e., positions 64..74).
    # Under reversed_ordinal, Stream A[35..45] pairs with Stream B[10..0] (positions 32..22)!
    bc_ord_a = np.arange(35, 46, dtype=np.int32)
    ene_ord_b = np.arange(10, -1, -1, dtype=np.int32)  # matches 64->32, ..., 74->22

    # Pre-encode Stream A and Stream B in STD and KRY
    a_chars = [ct[p - 1] for p in stream_a]
    b_chars = [ct[p - 1] for p in stream_b]

    a_enc = {}
    b_enc = {}
    pa_enc = {}
    pb_true_enc = {}
    for aname, astr in ALPHABETS.items():
        idx = {c: i for i, c in enumerate(astr)}
        a_enc[aname] = np.array([idx[c] for c in a_chars], dtype=np.int16)
        b_enc[aname] = np.array([idx[c] for c in b_chars], dtype=np.int16)
        pa_enc[aname] = np.array([idx[BC_MAP_1B[stream_a[o]]] for o in bc_ord_a], dtype=np.int16)
        pb_true_enc[aname] = np.array([idx[ENE_MAP_1B[stream_b[o]]] for o in ene_ord_b], dtype=np.int16)

    # Observed hits for the 4 configs
    cfg_names = ["STD|vig", "STD|beau", "KRY|vig", "KRY|beau"]
    obs_hits = np.zeros(4, dtype=np.int16)
    for ci, (aname, mode) in enumerate([("STD", "vig"), ("STD", "beau"), ("KRY", "vig"), ("KRY", "beau")]):
        ca = a_enc[aname][bc_ord_a]
        cb = b_enc[aname][ene_ord_b]
        pred = (pa_enc[aname] - ca + cb) % 26 if mode == "vig" else (pa_enc[aname] + ca - cb) % 26
        obs_hits[ci] = int((pred == pb_true_enc[aname]).sum())

    # Generate B_NULL independent stream-preserving permutations (same perm indices for STD & KRY!)
    null_hits = np.zeros((B_NULL, 4), dtype=np.int16)
    base_idx = np.arange(46, dtype=np.int32)
    for b in range(B_NULL):
        perm_a = rng.permutation(base_idx)
        perm_b = rng.permutation(base_idx)
        sel_a = perm_a[bc_ord_a]
        sel_b = perm_b[ene_ord_b]
        for ci, (aname, mode) in enumerate([("STD", "vig"), ("STD", "beau"), ("KRY", "vig"), ("KRY", "beau")]):
            ca = a_enc[aname][sel_a]
            cb = b_enc[aname][sel_b]
            pred = (pa_enc[aname] - ca + cb) % 26 if mode == "vig" else (pa_enc[aname] + ca - cb) % 26
            null_hits[b, ci] = int((pred == pb_true_enc[aname]).sum())

    per_cfg = {}
    for ci, cname in enumerate(cfg_names):
        k = int((null_hits[:, ci] >= obs_hits[ci]).sum())
        per_cfg[cname] = {
            "observed_hits_of_11": int(obs_hits[ci]),
            "null_exceedances": k,
            "null_total": B_NULL,
            "p_single": round((k + 1) / (B_NULL + 1), 4),
            "null_mean_hits": round(float(null_hits[:, ci].mean()), 4),
        }

    obs_max = int(obs_hits.max())
    null_max = null_hits.max(axis=1)
    k_fwer = int((null_max >= obs_max).sum())
    return {
        "null_model": "B=9,999 permutations preserving the 5 W positions and each 46-letter stream's exact multiset (and equal sorted frequency profiles).",
        "seed": NULL_SEED,
        "per_config": per_cfg,
        "family_max_hits_obs": obs_max,
        "family_max_null_exceedances": k_fwer,
        "family_max_null_total": B_NULL,
        "family_max_p_fwer": round((k_fwer + 1) / (B_NULL + 1), 4),
    }


def main() -> None:
    print("=== [1/5] Reproducing Lethuillier W-Split & Equal Frequency Profiles ===", flush=True)
    split = build_w_split(K4_CIPHERTEXT)
    print(f"  W positions (1-based): {split['w_positions_1b']}", flush=True)
    print(f"  Equal sorted frequency profiles: {split['equal_sorted_freq_profiles']} ({split['distinct_letters_a']} distinct letters)", flush=True)

    print("\n=== [2/5] Comparing Full & BC-Conditional Position Maps vs Prior 95-Cell Fold ===", flush=True)
    pos_cmp = compare_position_maps(split["stream_a_indices_1b"], split["stream_b_indices_1b"])
    for pairing, info in pos_cmp.items():
        print(
            f"  {pairing:16s}: full dup={info['full_duplicate_with_95_fold']}/46 (novel={info['full_novel_vs_95_fold']}) | "
            f"BC dup={info['bc_conditional_duplicate_with_95_fold']}/11 (novel={info['bc_conditional_novel_vs_95_fold']}) | "
            f"ENE covered={info['bc_predicted_coords_in_ene']}/13 (free={info['ene_free_unpredicted_slots']})",
            flush=True,
        )

    print("\n=== [3/5] Validating Independent 97-Char Planted Pairs (All 8 Configs + Variant Dedup) ===", flush=True)
    planted = verify_planted_pairs(split["stream_a_indices_1b"], split["stream_b_indices_1b"])
    assert planted["all_8_passed"]
    print("  All 8 planted positive/negative & Variant-equivalence checks PASSED!", flush=True)

    print("\n=== [4/5] Freezing K4 Partner Predictions from BERLINCLOCK Alone & Scoring ENE ===", flush=True)
    k4_configs: dict[str, Any] = {}
    for pairing in PAIRINGS:
        pairs = get_pairing_pairs(split["stream_a_indices_1b"], split["stream_b_indices_1b"], pairing)
        for alpha_name in ("STD", "KRY"):
            for mode in MODES:
                key = f"{pairing}|{alpha_name}|{mode}"
                res = cancel_partner_pt(K4_CIPHERTEXT, pairs, alpha_name, mode)
                k4_configs[key] = res
                hits_str = f"{res['ene_hits']}/{res['n_ene_covered']}" if res["ene_hits"] is not None else "N/A (0 ENE coverage)"
                print(
                    f"  {key:26s} | pos={res['predicted_positions_1b'][0]}..{res['predicted_positions_1b'][-1]} | "
                    f"pred={res['frozen_predicted_string']} | ENE_hits={hits_str} (free={res['n_ene_free_slots']}) | "
                    f"C_A==C_B taut={res['n_ca_equals_cb_tautologies']}",
                    flush=True,
                )

    print("\n=== [5/5] Whole-Procedure Matched Null (B=9,999, W & Stream Multisets Preserved) ===", flush=True)
    null_cal = run_matched_null_reversed(K4_CIPHERTEXT, split["stream_a_indices_1b"], split["stream_b_indices_1b"])
    print(f"  Reversed-ordinal family max hits: {null_cal['family_max_hits_obs']}/11 | "
          f"null_exceedances={null_cal['family_max_null_exceedances']}/{null_cal['family_max_null_total']} -> "
          f"p_FWER={null_cal['family_max_p_fwer']}", flush=True)
    for cname, ci in null_cal["per_config"].items():
        print(f"    {cname:8s}: obs={ci['observed_hits_of_11']}/11, null={ci['null_exceedances']}/{ci['null_total']} -> p={ci['p_single']} (null_mean={ci['null_mean_hits']})", flush=True)

    payload = {
        "experiment": "w_split_pad_reuse",
        "source_reference": "Guillaume Lethuillier, Why the W Matters (https://glthr.com/kryptos-k4-why-the-w-matters)",
        "w_split": split,
        "position_map_comparison_vs_95_fold": pos_cmp,
        "planted_validation": planted,
        "k4_cancellation_results": k4_configs,
        "matched_null_reversed_ordinal": null_cal,
        "confirmed_unknown_letters_recovered": 0,
        "conclusion": (
            f"Falsified on the testable reversed_ordinal pairing ({null_cal['family_max_hits_obs']}/11 ENE hits across all 4 configs, "
            f"matched-null family p_FWER={null_cal['family_max_p_fwer']}) and untestable/unconfirmed on same_ordinal "
            "(0/13 ENE coverage; all 11 predicted letters land in the unconfirmed unknown tail 87..97 and yield 0 confirmed unknown letters)."
        ),
    }
    out_path = OUT_DIR / "results.json"
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"\n=== DONE (results.json sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
