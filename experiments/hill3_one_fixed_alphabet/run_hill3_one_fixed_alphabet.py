"""Bounded Distinct-Alphabet 3x3 Invertible Affine Hill Test (K4).

Scope:
  - Direct 3x3 affine Hill ONLY (no transposition, no parameter tuning).
  - Fix KRYPTOS alphabet on ONE side; draw the OTHER side from the identical 132,989
    frozen keyword-mixed alphabets (`hill3_keyword_prediction`), both roles:
      1) PT_fixed_KRY: pi_PT = KRYPTOS, pi_CT in A_{132,989}
      2) CT_fixed_KRY: pi_CT = KRYPTOS, pi_PT in A_{132,989}
  - All 3 alignments (align in {0, 1, 2}), arbitrary invertible A in GL_3(Z_26) and b in Z_26^3,
    including ALL partially cribbed boundary blocks.
  - Skip exact already-certified overlaps:
      * (KRY, KRY) x 2 roles x 3 aligns = 6 raw settings (certified ZERO in hill3_keyword_prediction & w1)
      * (KRY, STD) x 3 aligns + (STD, KRY) x 3 aligns = 6 raw settings (certified ZERO in w1_hill3_trans_exact)
    => Raw: 797,934 | Already certified skipped: 12 | Newly tested: 797,922 | Unknown in bounded scope: 0.

Protocol:
  1. Verify identical 132,989 alphabet table (matching hill3_keyword_prediction SHA-256) and freeze scope.
  2. Independently verify dissimilar-alphabet round trips & positive controls (12 planted English positives:
     6 PT_fixed_KRY + 6 CT_fixed_KRY, 2 per alignment per role) using a separate forward encryptor.
     Distinguish block-defined positions from undefined boundary positions, and true-equivalent alphabet
     permutation witnesses from literal input keywords.
  3. Test BERLINCLOCK alone for forced ENE letters (within-alphabet vs across-all-survivors diversity).
  4. Exhaustive joint 24-crib feasibility across all 797,922 newly tested settings (both roles x 3 alignments).
  5. If exact zero: extract a simple hand-checkable mod-2 contradiction for one representative setting
     and run B=10 matched composition-preserving shuffle negative controls.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "experiments" / "running_key_followup" / "clue_blind" / "corpus_cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "hill3_keyword_prediction"))

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402
import run_hill3_keyword_prediction as shared_h3  # noqa: E402

N_TOTAL = 97
ALL_CRIBS = shared_h3.ALL_CRIBS
BC_CRIBS = shared_h3.BC_CRIBS
ENE_CRIBS = shared_h3.ENE_CRIBS

ROLES = ("PT_fixed_KRY", "CT_fixed_KRY")
B_SHUFFLES = 10
SHUFFLE_SEED = 2026120766
PLANTED_SEED = 2026120767


def make_inv_map_1d(alpha_str: str) -> np.ndarray:
    arr = np.empty(26, dtype=np.uint8)
    for pos, ch in enumerate(alpha_str):
        arr[ord(ch) - 65] = pos
    return arr


def block_defined_indices(align: int) -> list[int]:
    """Return exact 0-based positions covered by complete 3-char blocks for given align."""
    n_blocks = (N_TOTAL - align) // 3
    return list(range(align, align + 3 * n_blocks))


def encrypt_dissimilar_hill3(
    pt_str: str,
    pt_alpha: str,
    ct_alpha: str,
    M_enc: list[list[int]],
    v_enc: list[int],
    align: int,
) -> tuple[str, list[int]]:
    """Separate forward encryptor for dissimilar-alphabet 3x3 affine Hill.

    Only block-defined positions are encrypted; boundary positions outside complete 3-char blocks
    are explicitly returned as `undefined_boundary_positions` and left unchanged as sentinel.
    """
    pt_idx = {ch: i for i, ch in enumerate(pt_alpha)}
    ct_list = list(pt_str)
    covered = set()
    for start in range(align, N_TOTAL - 2, 3):
        pvec = [pt_idx[pt_str[start + k]] for k in range(3)]
        for r in range(3):
            cval = (M_enc[r][0] * pvec[0] + M_enc[r][1] * pvec[1] + M_enc[r][2] * pvec[2] + v_enc[r]) % 26
            ct_list[start + r] = ct_alpha[cval]
            covered.add(start + r)
    undef_pos = [i for i in range(N_TOTAL) if i not in covered]
    return "".join(ct_list), undef_pos


def vectorized_gf2_filter_row_distinct(
    pt_inv_maps: np.ndarray,
    ct_inv_maps: np.ndarray,
    ct_std: np.ndarray,
    eq_spec: list[tuple[int, int, int, int]],
    n_models: int,
) -> np.ndarray:
    """Exact GF(2) consistency filter across n_models distinct-alphabet pairs for one row r.

    pt_inv_maps and ct_inv_maps each have shape (n_models, 26) or (1, 26) (broadcastable).
    Zero false negatives!
    """
    k = len(eq_spec)
    aug = np.empty((n_models, k, 5), dtype=np.uint8)
    for i, (c0p, c1p, c2p, pch) in enumerate(eq_spec):
        aug[:, i, 0] = ct_inv_maps[:, ct_std[c0p]] & 1
        aug[:, i, 1] = ct_inv_maps[:, ct_std[c1p]] & 1
        aug[:, i, 2] = ct_inv_maps[:, ct_std[c2p]] & 1
        aug[:, i, 3] = 1
        aug[:, i, 4] = pt_inv_maps[:, pch] & 1

    cur_row = np.zeros(n_models, dtype=np.int32)
    idx_m = np.arange(n_models, dtype=np.int32)
    for col in range(4):
        piv = np.full(n_models, -1, dtype=np.int32)
        for r in range(k):
            eligible = (piv == -1) & (r >= cur_row) & (aug[:, r, col] == 1)
            piv[eligible] = r
        has_piv = (piv != -1)
        if not np.any(has_piv):
            continue
        hm = idx_m[has_piv]
        hr = cur_row[has_piv]
        hp = piv[has_piv]
        tmp = aug[hm, hr, :].copy()
        aug[hm, hr, :] = aug[hm, hp, :]
        aug[hm, hp, :] = tmp
        piv_vec = aug[hm, hr, :]
        for r in range(k):
            mask_r = (r != hr) & (aug[hm, r, col] == 1)
            if np.any(mask_r):
                aug[hm[mask_r], r, :] ^= piv_vec[mask_r]
        cur_row[has_piv] += 1

    lhs_zero = (aug[:, :, :4].sum(axis=2) == 0)
    bad = np.any(lhs_zero & (aug[:, :, 4] == 1), axis=1)
    return ~bad


def run_exact_two_crib_sweep_role(
    ct_str: str,
    role: str,
    inv_maps: np.ndarray,
    alphabets: list[str],
    rep_words: list[str],
    skip_indices: set[int],
) -> dict[str, Any]:
    """Exhaustive 24-crib sweep for ONE role (PT_fixed_KRY or CT_fixed_KRY) across all 3 alignments."""
    ct_std = np.array([ord(c) - 65 for c in ct_str], dtype=np.uint8)
    M = inv_maps.shape[0]
    kry_inv_1d = make_inv_map_1d(KRYPTOS_ALPHABET)
    kry_inv_2d = kry_inv_1d[None, :]  # (1, 26)

    # Mask out already-certified skip_indices
    active_mask_base = np.ones(M, dtype=bool)
    for si in skip_indices:
        active_mask_base[si] = False

    per_align = {}
    witnesses = []
    gf2_tot = 0
    gf13_tot = 0
    inv_tot = 0
    newly_tested_tot = 0

    for align in (0, 1, 2):
        by_row = shared_h3.get_row_equations_spec(ALL_CRIBS, align)
        mask = active_mask_base.copy()
        pt_maps = kry_inv_2d if role == "PT_fixed_KRY" else inv_maps
        ct_maps = inv_maps if role == "PT_fixed_KRY" else kry_inv_2d
        for r in range(3):
            mask &= vectorized_gf2_filter_row_distinct(pt_maps, ct_maps, ct_std, by_row[r], M)
        cand_ids = np.flatnonzero(mask)
        n_gf2 = int(len(cand_ids))
        n_gf13 = 0
        n_inv = 0

        for m_idx in cand_ids:
            m_int = int(m_idx)
            pt_imap = kry_inv_1d if role == "PT_fixed_KRY" else inv_maps[m_int]
            ct_imap = inv_maps[m_int] if role == "PT_fixed_KRY" else kry_inv_1d
            pt_alpha_str = KRYPTOS_ALPHABET if role == "PT_fixed_KRY" else alphabets[m_int]

            sols13 = []
            ok13 = True
            for r in range(3):
                X13 = [[int(ct_imap[ct_std[c0]]) % 13, int(ct_imap[ct_std[c1]]) % 13, int(ct_imap[ct_std[c2]]) % 13, 1]
                       for c0, c1, c2, _ in by_row[r]]
                y13 = [int(pt_imap[pch]) % 13 for _, _, _, pch in by_row[r]]
                ok, pt, bs = shared_h3.solve_linear_system_mod_p(X13, y13, 13)
                if not ok:
                    ok13 = False
                    break
                sols13.append((pt, bs))
            if not ok13:
                continue
            n_gf13 += 1

            sols2 = []
            for r in range(3):
                X2 = [[int(ct_imap[ct_std[c0]]) & 1, int(ct_imap[ct_std[c1]]) & 1, int(ct_imap[ct_std[c2]]) & 1, 1]
                      for c0, c1, c2, _ in by_row[r]]
                y2 = [int(pt_imap[pch]) & 1 for _, _, _, pch in by_row[r]]
                ok, pt, bs = shared_h3.solve_linear_system_mod_p(X2, y2, 2)
                assert ok
                sols2.append((pt, bs))

            inv2_ok, wit2 = shared_h3.check_invertible_exists_mod_p(sols2, 2)
            if not inv2_ok:
                continue
            inv13_ok, wit13 = shared_h3.check_invertible_exists_mod_p(sols13, 13)
            if not inv13_ok:
                continue

            # Enumerate all invertible mod-2 and mod-13 witnesses (up to cap) to capture ambiguity honestly
            def enum_inv_mod(sols_p: list[tuple[list[int], list[list[int]]]], p: int, cap: int = 16) -> list[list[list[int]]]:
                dims_p = [len(bs) for _, bs in sols_p]
                if (p ** dims_p[0]) * (p ** dims_p[1]) * (p ** dims_p[2]) > 3000:
                    _, one = shared_h3.check_invertible_exists_mod_p(sols_p, p)
                    return [one] if one is not None else []
                sp = [shared_h3.enumerate_row_space(pt, bs, p) for pt, bs in sols_p]
                res_list = []
                for r0 in sp[0]:
                    for r1 in sp[1]:
                        c0 = (r0[1] * r1[2] - r0[2] * r1[1]) % p
                        c1 = (r0[2] * r1[0] - r0[0] * r1[2]) % p
                        c2 = (r0[0] * r1[1] - r0[1] * r1[0]) % p
                        if c0 == 0 and c1 == 0 and c2 == 0:
                            continue
                        for r2 in sp[2]:
                            if (c0 * r2[0] + c1 * r2[1] + c2 * r2[2]) % p != 0:
                                res_list.append([r0, r1, r2])
                                if len(res_list) >= cap:
                                    return res_list
                return res_list

            wits2 = enum_inv_mod(sols2, 2, cap=16)
            wits13 = enum_inv_mod(sols13, 13, cap=16)
            n_inv += 1
            decs = []
            for w2 in wits2:
                for w13 in wits13:
                    Ab_26 = [
                        [w13[r][j] if (w13[r][j] % 2 == w2[r][j]) else w13[r][j] + 13 for j in range(4)]
                        for r in range(3)
                    ]
                    pt_chars = ["?"] * N_TOTAL
                    for start in range(align, N_TOTAL - 2, 3):
                        cvec = [int(ct_imap[ct_std[start + k]]) for k in range(3)]
                        for r in range(3):
                            val = (Ab_26[r][0] * cvec[0] + Ab_26[r][1] * cvec[1] + Ab_26[r][2] * cvec[2] + Ab_26[r][3]) % 26
                            pt_chars[start + r] = pt_alpha_str[val]
                    for pos, ch in ALL_CRIBS:
                        assert pt_chars[pos] == ch
                    decs.append("".join(pt_chars))
            witnesses.append({
                "role": role,
                "align": align,
                "other_alphabet_idx": m_int,
                "rep_word_of_equiv_class": rep_words[m_int],
                "other_alphabet": alphabets[m_int],
                "n_invertible_Ab_solutions": len(decs),
                "decrypted_block_defined_solutions": decs,
            })

        n_tested = int(active_mask_base.sum())
        newly_tested_tot += n_tested
        gf2_tot += n_gf2
        gf13_tot += n_gf13
        inv_tot += n_inv
        per_align[f"align_{align}"] = {
            "newly_tested": n_tested,
            "skipped_already_certified": len(skip_indices),
            "gf2_consistent": n_gf2,
            "gf2_and_gf13_consistent": n_gf13,
            "invertible_z26_witnesses": n_inv,
        }

    return {
        "role": role,
        "newly_tested_total": newly_tested_tot,
        "skipped_total": 3 * len(skip_indices),
        "gf2_consistent_total": gf2_tot,
        "gf2_and_gf13_consistent_total": gf13_tot,
        "invertible_z26_witnesses_total": inv_tot,
        "per_align": per_align,
        "witnesses": witnesses,
    }


def bc_only_forced_ene_distinct(
    ct_std: np.ndarray,
    pt_imap: np.ndarray,
    ct_imap: np.ndarray,
    pt_alpha_str: str,
    align: int,
) -> dict[str, Any]:
    """BC-only implicit forced-ENE check for ONE fixed dissimilar (pt_alpha, ct_alpha, align)."""
    bc_rows = shared_h3.get_row_equations_spec(BC_CRIBS, align)
    ene_rows = shared_h3.get_row_equations_spec(ENE_CRIBS, align)

    sols_by_p: dict[int, list[tuple[list[int], list[list[int]]]]] = {}
    for p in (2, 13):
        sols_p = []
        for r in range(3):
            Xp = [[int(ct_imap[ct_std[c0]]) % p, int(ct_imap[ct_std[c1]]) % p, int(ct_imap[ct_std[c2]]) % p, 1]
                  for c0, c1, c2, _ in bc_rows[r]]
            yp = [int(pt_imap[pch]) % p for _, _, _, pch in bc_rows[r]]
            ok, pt, bs = shared_h3.solve_linear_system_mod_p(Xp, yp, p)
            if not ok:
                return {"bc_consistent": False}
            sols_p.append((pt, bs))
        sols_by_p[p] = sols_p

    forced_val_by_p: dict[int, dict[int, int | None]] = {2: {}, 13: {}}
    for p in (2, 13):
        sols_p = sols_by_p[p]
        dims = [len(bs) for _, bs in sols_p]
        total_size = (p ** dims[0]) * (p ** dims[1]) * (p ** dims[2])
        if total_size <= 3000:
            spaces = [shared_h3.enumerate_row_space(pt, bs, p) for pt, bs in sols_p]
            valid_rows: list[set[tuple[int, int, int, int]]] = [set(), set(), set()]
            for r0 in spaces[0]:
                t0 = tuple(r0)
                for r1 in spaces[1]:
                    c0 = (r0[1] * r1[2] - r0[2] * r1[1]) % p
                    c1 = (r0[2] * r1[0] - r0[0] * r1[2]) % p
                    c2 = (r0[0] * r1[1] - r0[1] * r1[0]) % p
                    if c0 == 0 and c1 == 0 and c2 == 0:
                        continue
                    t1 = tuple(r1)
                    for r2 in spaces[2]:
                        if (c0 * r2[0] + c1 * r2[1] + c2 * r2[2]) % p != 0:
                            valid_rows[0].add(t0)
                            valid_rows[1].add(t1)
                            valid_rows[2].add(tuple(r2))
            if not valid_rows[0]:
                return {"bc_consistent": False}
            for r in range(3):
                for c0, c1, c2, _ in ene_rows[r]:
                    pos = c0 + r
                    cext = (int(ct_imap[ct_std[c0]]) % p, int(ct_imap[ct_std[c1]]) % p, int(ct_imap[ct_std[c2]]) % p, 1)
                    vals = {(rv[0] * cext[0] + rv[1] * cext[1] + rv[2] * cext[2] + rv[3]) % p for rv in valid_rows[r]}
                    forced_val_by_p[p][pos] = next(iter(vals)) if len(vals) == 1 else None
        else:
            inv_ok, _ = shared_h3.check_invertible_exists_mod_p(sols_p, p)
            if not inv_ok:
                return {"bc_consistent": False}
            for r in range(3):
                pt, bs = sols_p[r]
                for c0, c1, c2, _ in ene_rows[r]:
                    pos = c0 + r
                    cext = (int(ct_imap[ct_std[c0]]) % p, int(ct_imap[ct_std[c1]]) % p, int(ct_imap[ct_std[c2]]) % p, 1)
                    if all((sum(cext[j] * bv[j] for j in range(4)) % p) == 0 for bv in bs):
                        forced_val_by_p[p][pos] = sum(cext[j] * pt[j] for j in range(4)) % p
                    else:
                        forced_val_by_p[p][pos] = None

    forced_preds: dict[int, str] = {}
    forced_hits = 0
    for pos, true_ch in ENE_CRIBS:
        v2 = forced_val_by_p[2][pos]
        v13 = forced_val_by_p[13][pos]
        if v2 is not None and v13 is not None:
            v26 = v13 if (v13 % 2 == v2) else v13 + 13
            pred_ch = pt_alpha_str[v26]
            forced_preds[pos] = pred_ch
            if pred_ch == true_ch:
                forced_hits += 1

    return {
        "bc_consistent": True,
        "n_forced_ene": len(forced_preds),
        "n_abstained_ene": len(ENE_CRIBS) - len(forced_preds),
        "forced_ene_hits": forced_hits,
        "forced_preds": forced_preds,
    }


def analyze_bc_only_role(
    ct_str: str,
    role: str,
    inv_maps: np.ndarray,
    alphabets: list[str],
    skip_indices: set[int],
    sample_limit: int = 2000,
) -> dict[str, Any]:
    """Quantify BC-only survival, within-alphabet forced ENE, and across-survivor diversity."""
    ct_std = np.array([ord(c) - 65 for c in ct_str], dtype=np.uint8)
    kry_inv_1d = make_inv_map_1d(KRYPTOS_ALPHABET)
    sampled_ids = [m for m in range(len(alphabets)) if m not in skip_indices][:sample_limit]
    global_sets: dict[int, set[str]] = {pos: set() for pos, _ in ENE_CRIBS}
    per_align = {}
    tot_surv = 0

    for align in (0, 1, 2):
        n_surv = 0
        f_counts: list[int] = []
        max_hits = 0
        for m in sampled_ids:
            pt_imap = kry_inv_1d if role == "PT_fixed_KRY" else inv_maps[m]
            ct_imap = inv_maps[m] if role == "PT_fixed_KRY" else kry_inv_1d
            pt_alpha_str = KRYPTOS_ALPHABET if role == "PT_fixed_KRY" else alphabets[m]
            res = bc_only_forced_ene_distinct(ct_std, pt_imap, ct_imap, pt_alpha_str, align)
            if not res["bc_consistent"]:
                continue
            n_surv += 1
            f_counts.append(res["n_forced_ene"])
            if res["forced_ene_hits"] > max_hits:
                max_hits = res["forced_ene_hits"]
            for pos, ch in res["forced_preds"].items():
                global_sets[pos].add(ch)
        tot_surv += n_surv
        per_align[f"align_{align}"] = {
            "sampled_alphabets": len(sampled_ids),
            "bc_survivors": n_surv,
            "survival_rate": round(n_surv / len(sampled_ids), 4),
            "mean_forced_ene": round(float(np.mean(f_counts)), 2) if f_counts else 0.0,
            "mean_abstained_ene": round(13.0 - float(np.mean(f_counts)), 2) if f_counts else 13.0,
            "max_forced_hits": max_hits,
        }

    return {
        "role": role,
        "sampled_pairs": 3 * len(sampled_ids),
        "bc_survivors_in_sample": tot_surv,
        "globally_forced_ene_across_survivors": sum(1 for p in global_sets if len(global_sets[p]) == 1),
        "distinct_forced_letters_per_ene_pos": {str(p): len(global_sets[p]) for p in sorted(global_sets)},
        "per_align": per_align,
    }


def extract_representative_mod2_contradiction(
    ct_str: str,
    role: str,
    other_alpha: str,
    other_label: str,
    align: int,
) -> dict[str, Any]:
    """Extract a minimal hand-verifiable mod-2 XOR contradiction on one representative setting."""
    ct_std = np.array([ord(c) - 65 for c in ct_str], dtype=np.uint8)
    kry_inv = make_inv_map_1d(KRYPTOS_ALPHABET)
    oth_inv = make_inv_map_1d(other_alpha)
    pt_imap = kry_inv if role == "PT_fixed_KRY" else oth_inv
    ct_imap = oth_inv if role == "PT_fixed_KRY" else kry_inv
    by_row = shared_h3.get_row_equations_spec(ALL_CRIBS, align)

    for r in range(3):
        eqs = by_row[r]
        vecs = [
            (
                int(ct_imap[ct_std[c0]]) & 1,
                int(ct_imap[ct_std[c1]]) & 1,
                int(ct_imap[ct_std[c2]]) & 1,
                1,
                int(pt_imap[pch]) & 1,
            )
            for c0, c1, c2, pch in eqs
        ]
        # Find smallest subset (size 2..5) whose XOR on cols 0..3 is (0,0,0,0) and col 4 is 1!
        for sz in (2, 3, 4, 5):
            for comb in itertools.combinations(range(len(eqs)), sz):
                x0 = x1 = x2 = x3 = xp = 0
                for idx_e in comb:
                    v = vecs[idx_e]
                    x0 ^= v[0]
                    x1 ^= v[1]
                    x2 ^= v[2]
                    x3 ^= v[3]
                    xp ^= v[4]
                if (x0, x1, x2, x3) == (0, 0, 0, 0) and xp == 1:
                    terms = []
                    for idx_e in comb:
                        c0, c1, c2, pch = eqs[idx_e]
                        pos = c0 + r
                        terms.append({
                            "pos_0b": pos,
                            "block_0b": [c0, c1, c2],
                            "ct_block": ct_str[c0 : c2 + 1],
                            "pt_char": chr(65 + pch),
                            "ct_bits_mod2": [vecs[idx_e][0], vecs[idx_e][1], vecs[idx_e][2]],
                            "pt_bit_mod2": vecs[idx_e][4],
                        })
                    return {
                        "role": role,
                        "other_label": other_label,
                        "other_alphabet": other_alpha,
                        "align": align,
                        "row_r": r,
                        "subset_size": sz,
                        "xor_sum_lhs_mod2": [x0, x1, x2, x3],
                        "xor_sum_rhs_mod2": xp,
                        "terms": terms,
                    }
    raise RuntimeError("No mod-2 contradiction found for representative!")


def run_planted_positive_gate(
    alphabets: list[str],
    rep_words: list[str],
    inv_maps: np.ndarray,
    skip_indices: set[int],
) -> dict[str, Any]:
    """Verify 12 dissimilar-alphabet planted English positives (6 per role, 2 per align) using separate encryptor."""
    rng = random.Random(PLANTED_SEED)
    raw = (CORPUS_DIR / "pg103.txt").read_text(encoding="utf-8", errors="ignore").upper()
    prose = re.sub(r"[^A-Z]", "", raw)
    M = len(alphabets)
    active_ids = [i for i in range(M) if i not in skip_indices]

    cases = []
    for c_idx in range(12):
        role = ROLES[c_idx % 2]
        align = (c_idx // 2) % 3
        m_true = rng.choice(active_ids)
        other_alpha = alphabets[m_true]
        pt_alpha = KRYPTOS_ALPHABET if role == "PT_fixed_KRY" else other_alpha
        ct_alpha = other_alpha if role == "PT_fixed_KRY" else KRYPTOS_ALPHABET
        assert pt_alpha != ct_alpha

        off = 30000 + c_idx * 500
        pt_list = list(prose[off : off + N_TOTAL])
        for pos, ch in ALL_CRIBS:
            pt_list[pos] = ch
        pt_true = "".join(pt_list)

        M_enc = shared_h3.random_gl3_z26(rng)
        v_enc = [rng.randrange(26) for _ in range(3)]
        ct_syn, undef_pos = encrypt_dissimilar_hill3(pt_true, pt_alpha, ct_alpha, M_enc, v_enc, align)

        # Sweep the matching role across ALL 398,961 newly tested settings!
        sweep = run_exact_two_crib_sweep_role(ct_syn, role, inv_maps, alphabets, rep_words, skip_indices)
        # Verify block-defined positions match pt_true identically AND undefined boundary positions are '?'!
        defined_pos = block_defined_indices(align)
        found = False
        n_ab_sols = 0
        for w in sweep["witnesses"]:
            if w["align"] == align and w["other_alphabet"] == other_alpha:
                n_ab_sols = w["n_invertible_Ab_solutions"]
                for dec in w["decrypted_block_defined_solutions"]:
                    if all(dec[i] == pt_true[i] for i in defined_pos) and all(dec[i] == "?" for i in undef_pos):
                        found = True
                        break
                if found:
                    break
        assert found, f"Planted dissimilar positive failed on case {c_idx} ({role}, align={align})!"
        cases.append({
            "case_id": c_idx + 1,
            "role": role,
            "align": align,
            "rep_word_of_equiv_class": rep_words[m_true],
            "n_block_defined_chars": len(defined_pos),
            "undefined_boundary_positions_0b": undef_pos,
            "total_witnesses_in_role_sweep": sweep["invertible_z26_witnesses_total"],
            "n_invertible_Ab_solutions_for_true_alpha": n_ab_sols,
            "equiv_alphabet_and_block_pt_recovered": found,
        })

    return {
        "n_planted": len(cases),
        "all_12_passed": True,
        "mean_witnesses_per_planted": round(float(np.mean([c["total_witnesses_in_role_sweep"] for c in cases])), 2),
        "note_equiv_vs_literal": "Recovery identifies the unique 26-char alphabet permutation equivalence class (multiple dictionary keywords can map to the same permutation).",
        "note_boundary": "Only block-defined positions (96 chars for align 0/1; 93 chars for align 2) are regenerated by the 3x3 block model; boundary positions remain '?' and are never conflated with 97-char regeneration.",
        "cases": cases,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/6] Loading Identical 132,989 Frozen Alphabets & Auditing Exact Overlap ===", flush=True)
    alphabets, rep_words, inv_maps = shared_h3.build_deduped_alphabets()
    alpha_sha = hashlib.sha256("\n".join(alphabets).encode("ascii")).hexdigest()[:16]
    # Assert bit-for-bit match with hill3_keyword_prediction!
    prior_scope = json.loads((ROOT / "experiments" / "hill3_keyword_prediction" / "frozen_scope.json").read_text(encoding="utf-8"))
    assert alpha_sha == prior_scope["alphabet_space"]["alphabets_sha256"]
    assert len(alphabets) == 132989

    idx_kry = alphabets.index(KRYPTOS_ALPHABET)
    idx_std = alphabets.index(STD_ALPHABET)
    skip_indices = {idx_kry, idx_std}  # 2 alphabets x 3 aligns = 6 skipped per role -> 12 skipped total!

    scope = {
        "experiment": "hill3_one_fixed_alphabet",
        "model": "Direct 3x3 invertible affine Hill with KRYPTOS fixed on one side and the other from the identical 132,989 frozen keyword-mixed alphabets (both PT_fixed_KRY and CT_fixed_KRY, all 3 alignments, partial blocks included; no transposition or tuning).",
        "alphabets_sha256_matches_hill3_keyword_prediction": alpha_sha,
        "counts_accounting": {
            "raw_total_settings": 2 * len(alphabets) * 3,
            "already_certified_skipped": 12,
            "already_certified_breakdown": {
                "KRY_KRY_both_roles_3_aligns": "6 raw settings (3 unique pairs) already certified ZERO in hill3_keyword_prediction and w1_hill3_trans_exact",
                "KRY_STD_and_STD_KRY_3_aligns": "6 raw settings already certified ZERO in w1_hill3_trans_exact",
                "H45_and_H73_note": "H45 probed only a small ~17-keyword subset; H73 used ENABLE1 only as outer Vig/Beau key with 3 shared Hill alphabets (0 overlap with distinct KRY+dict pairs). Only the 12 exact-certified (KRY,KRY)/(KRY,STD)/(STD,KRY) settings are skipped.",
            },
            "newly_tested_settings": 2 * (len(alphabets) - len(skip_indices)) * 3,
            "unknown_within_bounded_scope": 0,
            "outside_bounded_scope": "Arbitrary 26! x 26! distinct letter permutations remain outside this bounded scope.",
        },
    }
    scope_bytes = (json.dumps(scope, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "frozen_scope.json").write_bytes(scope_bytes)
    scope_sha = hashlib.sha256(scope_bytes).hexdigest()[:16]
    print(f"  Raw={scope['counts_accounting']['raw_total_settings']:,d} | Skipped={scope['counts_accounting']['already_certified_skipped']} | Newly tested={scope['counts_accounting']['newly_tested_settings']:,d} (scope sha256={scope_sha})", flush=True)

    print("\n=== [2/6] Verifying 12 Dissimilar-Alphabet Planted English Positives (Both Roles) ===", flush=True)
    t_pl = time.perf_counter()
    planted = run_planted_positive_gate(alphabets, rep_words, inv_maps, skip_indices)
    print(f"  Planted gate PASSED 12/12 in {time.perf_counter()-t_pl:.2f}s (mean witnesses={planted['mean_witnesses_per_planted']})", flush=True)

    print("\n=== [3/6] Real K4: BC-Only Forced-ENE & Diversity Analysis (Both Roles) ===", flush=True)
    t_bc = time.perf_counter()
    k4_bc = {
        role: analyze_bc_only_role(K4_CIPHERTEXT, role, inv_maps, alphabets, skip_indices, sample_limit=2000)
        for role in ROLES
    }
    for role, info in k4_bc.items():
        print(f"  {role}: sampled={info['sampled_pairs']:,d}, survivors={info['bc_survivors_in_sample']:,d}, globally_forced_ENE={info['globally_forced_ene_across_survivors']}/13", flush=True)

    print("\n=== [4/6] Real K4: Exhaustive Joint 24-Crib Sweep (All 797,922 Newly Tested Settings) ===", flush=True)
    t_k4 = time.perf_counter()
    k4_sweep = {
        role: run_exact_two_crib_sweep_role(K4_CIPHERTEXT, role, inv_maps, alphabets, rep_words, skip_indices)
        for role in ROLES
    }
    tot_wit = sum(v["invertible_z26_witnesses_total"] for v in k4_sweep.values())
    for role, info in k4_sweep.items():
        print(
            f"  {role}: newly_tested={info['newly_tested_total']:,d} | "
            f"GF(2)={info['gf2_consistent_total']} | GF(2)&GF(13)={info['gf2_and_gf13_consistent_total']} | "
            f"invertible Z_26 witnesses={info['invertible_z26_witnesses_total']}",
            flush=True,
        )
    print(f"  K4 exhaustive sweep completed in {time.perf_counter()-t_k4:.2f}s | total witnesses = {tot_wit}", flush=True)

    print("\n=== [5/6] Extracting Simple Hand-Verifiable Mod-2 Contradiction for Representative ===", flush=True)
    pal_alpha = shared_h3.make_keyed_alphabet("PALIMPSEST")
    rep_contra = extract_representative_mod2_contradiction(K4_CIPHERTEXT, "CT_fixed_KRY", pal_alpha, "PALIMPSEST", align=0)
    print(f"  Representative contradiction: {rep_contra['role']} / PT={rep_contra['other_label']} / align={rep_contra['align']} / row={rep_contra['row_r']} (size={rep_contra['subset_size']}, XOR LHS={rep_contra['xor_sum_lhs_mod2']}, RHS={rep_contra['xor_sum_rhs_mod2']})", flush=True)

    print(f"\n=== [6/6] Running B={B_SHUFFLES} Matched Composition-Preserving Shuffle Negative Controls ===", flush=True)
    t_sh = time.perf_counter()
    rng = np.random.default_rng(SHUFFLE_SEED)
    k4_chars = np.array(list(K4_CIPHERTEXT))
    shuf_gf2_pt, shuf_gf2_ct, shuf_wit = [], [], []
    for b in range(B_SHUFFLES):
        shuf_str = "".join(rng.permutation(k4_chars))
        r_pt = run_exact_two_crib_sweep_role(shuf_str, "PT_fixed_KRY", inv_maps, alphabets, rep_words, skip_indices)
        r_ct = run_exact_two_crib_sweep_role(shuf_str, "CT_fixed_KRY", inv_maps, alphabets, rep_words, skip_indices)
        shuf_gf2_pt.append(r_pt["gf2_consistent_total"])
        shuf_gf2_ct.append(r_ct["gf2_consistent_total"])
        shuf_wit.append(r_pt["invertible_z26_witnesses_total"] + r_ct["invertible_z26_witnesses_total"])
    neg_ctrl = {
        "B_shuffles": B_SHUFFLES,
        "seed": SHUFFLE_SEED,
        "elapsed_sec": round(time.perf_counter() - t_sh, 2),
        "PT_fixed_KRY_gf2_mean": round(float(np.mean(shuf_gf2_pt)), 2),
        "CT_fixed_KRY_gf2_mean": round(float(np.mean(shuf_gf2_ct)), 2),
        "total_invertible_witnesses_across_B": int(sum(shuf_wit)),
        "per_shuffle_gf2_pt": shuf_gf2_pt,
        "per_shuffle_gf2_ct": shuf_gf2_ct,
        "per_shuffle_witnesses": shuf_wit,
    }
    print(f"  {B_SHUFFLES} shuffles finished in {neg_ctrl['elapsed_sec']}s: GF(2) means PT={neg_ctrl['PT_fixed_KRY_gf2_mean']}, CT={neg_ctrl['CT_fixed_KRY_gf2_mean']}, total witnesses={neg_ctrl['total_invertible_witnesses_across_B']}", flush=True)

    payload = {
        "experiment": "hill3_one_fixed_alphabet",
        "frozen_scope_sha256": scope_sha,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "counts_accounting": scope["counts_accounting"],
        "planted_positive_gate": planted,
        "k4_bc_only_analysis": k4_bc,
        "k4_exhaustive_two_crib": k4_sweep,
        "representative_contradiction": rep_contra,
        "matched_shuffle_controls": neg_ctrl,
        "unknown_plaintext_recovered": 0 if tot_wit == 0 else "CHECK_WITNESSES",
        "bounded_status": "EXACT_ZERO_BOUNDED_PROOF" if tot_wit == 0 else "WITNESS_FOUND",
    }
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "results.json").write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"\n=== DONE in {payload['total_elapsed_sec']}s | status={payload['bounded_status']} | recovered={payload['unknown_plaintext_recovered']} (results.json sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
