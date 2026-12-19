"""Exact 3x3 Invertible Affine Hill: Sculpture x Dictionary Distinct Keyword-Mixed Alphabets (K4).

Frozen Primary Finite Set:
  - One side from the canonical documented 80-word sculpture manifest (`hill3_keyword_prediction`,
    79 unique alphabets; 78 active after excluding already-certified KRYPTOS).
  - Other side from the identical 132,989 frozen keyword-mixed catalog (132,988 excl. KRYPTOS).
  - Both roles, all 3 alignments (align in {0, 1, 2}), arbitrary invertible A in GL_3(Z_26)
    and offset b in Z_26^3, including all partially cribbed boundary blocks.
  - Exact deduplication & prior-certified exclusions:
      * Raw both-roles ordered pairs x 3 aligns: 79 * 132,989 * 2 * 3 = 63,036,786
      * Dedup recurring S x S ordered pairs:     79 * 79 * 3          =     18,723
      * Diagonal PT == CT (hill3_keyword_pred):  79 * 3               =        237
      * Prior KRYPTOS on either side (hill3_one):2 * 132,988 * 3      =    797,928
      * Newly tested primary set:                20,739,966 * 3       = 62,219,898
      * Unknown within finished primary scope:   0

Exact Pruning / Signature-Join Algorithm (Zero False Negatives):
  - Role B (CT in S_78, PT in A_132988 \ S_78): index PT by exact 24-bit parity pattern;
    for each CT in S_78 enumerate ColSpace(X_0) x ColSpace(X_1) x ColSpace(X_2) (<= 4,096)
    and look up matching PT indices.
  - Role A (PT in S_78, CT in A_132988, CT != PT): group CT by exact parity signature on
    the distinct ciphertext letters appearing in the crib blocks; intersect 78-bit PT masks
    across ColSpace(X_0), ColSpace(X_1), ColSpace(X_2).
  - All GF(2) survivors are checked sequentially by exact per-row GF(13) elimination +
    coupled GL_3(F_2) x GL_3(F_13) invertibility + CRT + full defined-block re-encryption.
  - Verified against an exhaustive small-catalog brute-force oracle (0 discrepancies) before K4.

Thread constraint: single-threaded (<= 2 threads).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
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
sys.path.insert(0, str(ROOT / "experiments" / "hill3_one_fixed_alphabet"))

from k4.ciphers import make_keyed_alphabet  # noqa: E402
from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET  # noqa: E402
import run_hill3_keyword_prediction as shared_h3  # noqa: E402
import run_hill3_one_fixed_alphabet as one_h3  # noqa: E402

N_TOTAL = 97
ALL_CRIBS = shared_h3.ALL_CRIBS
B_SHUFFLES = 5
SHUFFLE_SEED = 2026120791
PLANTED_SEED = 2026120792


def gf2_colspace_masks(X_cols: list[int]) -> list[int]:
    """Return sorted unique list of all vectors in span_F2(X_cols) (each vector is an int bitmask).

    X_cols is a list of 4 ints (columns 0, 1, 2, const-1 of X_r mod 2, each k_r-bit int).
    At most 16 elements!
    """
    basis: list[int] = []
    for v in X_cols:
        cur = v
        for b in basis:
            if cur ^ b < cur:
                cur ^= b
        if cur:
            basis.append(cur)
    # Enumerate all 2^len(basis) XOR combinations
    span = [0]
    for b in basis:
        span.extend([s ^ b for s in span])
    return span


def build_row_specs_with_ct_letters(ct_std: np.ndarray, align: int) -> tuple[
    list[list[tuple[int, int, int, int]]],
    list[int],
    dict[int, int],
]:
    """Return (by_row, unique_ct_letters_in_crib_blocks, letter_to_bitpos)."""
    by_row = shared_h3.get_row_equations_spec(ALL_CRIBS, align)
    ct_letters = sorted({int(ct_std[p]) for r in range(3) for c0, c1, c2, _ in by_row[r] for p in (c0, c1, c2)})
    l2b = {ch: i for i, ch in enumerate(ct_letters)}
    return by_row, ct_letters, l2b


def compute_ct_colspaces_from_bits(
    ct_parity_bits: int,
    by_row: list[list[tuple[int, int, int, int]]],
    ct_std: np.ndarray,
    l2b: dict[int, int],
) -> tuple[list[int], list[int], list[int]]:
    """Compute exact GF(2) column spaces (C_0, C_1, C_2) from the packed parity bits of crib CT letters."""
    out = []
    for r in range(3):
        eqs = by_row[r]
        c0_m = c1_m = c2_m = c3_m = 0
        for i, (p0, p1, p2, _) in enumerate(eqs):
            bit = 1 << i
            if (ct_parity_bits >> l2b[int(ct_std[p0])]) & 1:
                c0_m |= bit
            if (ct_parity_bits >> l2b[int(ct_std[p1])]) & 1:
                c1_m |= bit
            if (ct_parity_bits >> l2b[int(ct_std[p2])]) & 1:
                c2_m |= bit
            c3_m |= bit
        out.append(gf2_colspace_masks([c0_m, c1_m, c2_m, c3_m]))
    return out[0], out[1], out[2]


def check_gf13_and_invertible_witness(
    ct_str: str,
    ct_std: np.ndarray,
    pt_idx: int,
    ct_idx: int,
    align: int,
    by_row: list[list[tuple[int, int, int, int]]],
    inv_maps: np.ndarray,
    alphabets: list[str],
    rep_words: list[str],
) -> tuple[bool, bool, dict[str, Any] | None]:
    """Given an exact GF(2)-consistent (pt_idx, ct_idx, align), verify GF(13) + coupled GL_3(Z_26) invertibility.

    Returns (passed_gf13_row0, passed_gf13_all3, witness_or_None).
    """
    pt_imap = inv_maps[pt_idx]
    ct_imap = inv_maps[ct_idx]

    # Row 0 first (fast exact reject of 99.9965%!)
    sols13 = []
    for r in range(3):
        X13 = [[int(ct_imap[ct_std[c0]]) % 13, int(ct_imap[ct_std[c1]]) % 13, int(ct_imap[ct_std[c2]]) % 13, 1]
               for c0, c1, c2, _ in by_row[r]]
        y13 = [int(pt_imap[pch]) % 13 for _, _, _, pch in by_row[r]]
        ok, pt, bs = shared_h3.solve_linear_system_mod_p(X13, y13, 13)
        if not ok:
            return (r > 0), False, None
        sols13.append((pt, bs))

    # Re-solve GF(2) spaces & verify coupled invertibility over F_2 and F_13
    sols2 = []
    for r in range(3):
        X2 = [[int(ct_imap[ct_std[c0]]) & 1, int(ct_imap[ct_std[c1]]) & 1, int(ct_imap[ct_std[c2]]) & 1, 1]
              for c0, c1, c2, _ in by_row[r]]
        y2 = [int(pt_imap[pch]) & 1 for _, _, _, pch in by_row[r]]
        ok, pt, bs = shared_h3.solve_linear_system_mod_p(X2, y2, 2)
        assert ok
        sols2.append((pt, bs))

    inv2_ok, _ = shared_h3.check_invertible_exists_mod_p(sols2, 2)
    if not inv2_ok:
        return True, True, None
    inv13_ok, _ = shared_h3.check_invertible_exists_mod_p(sols13, 13)
    if not inv13_ok:
        return True, True, None

    # Enumerate invertible witnesses (up to cap=16) and independently verify full defined-block re-encryption!
    def enum_inv(sols_p: list[tuple[list[int], list[list[int]]]], p: int, cap: int = 16) -> list[list[list[int]]]:
        dims = [len(bs) for _, bs in sols_p]
        if (p ** dims[0]) * (p ** dims[1]) * (p ** dims[2]) > 3000:
            _, one = shared_h3.check_invertible_exists_mod_p(sols_p, p)
            return [one] if one is not None else []
        sp = [shared_h3.enumerate_row_space(pt, bs, p) for pt, bs in sols_p]
        res = []
        for r0 in sp[0]:
            for r1 in sp[1]:
                c0 = (r0[1] * r1[2] - r0[2] * r1[1]) % p
                c1 = (r0[2] * r1[0] - r0[0] * r1[2]) % p
                c2 = (r0[0] * r1[1] - r0[1] * r1[0]) % p
                if c0 == 0 and c1 == 0 and c2 == 0:
                    continue
                for r2 in sp[2]:
                    if (c0 * r2[0] + c1 * r2[1] + c2 * r2[2]) % p != 0:
                        res.append([r0, r1, r2])
                        if len(res) >= cap:
                            return res
        return res

    w2s = enum_inv(sols2, 2, 16)
    w13s = enum_inv(sols13, 13, 16)
    pt_alpha = alphabets[pt_idx]
    ct_alpha = alphabets[ct_idx]
    defined_pos = one_h3.block_defined_indices(align)
    decs = []
    for w2 in w2s:
        for w13 in w13s:
            Ab_26 = [
                [w13[r][j] if (w13[r][j] % 2 == w2[r][j]) else w13[r][j] + 13 for j in range(4)]
                for r in range(3)
            ]
            pt_chars = ["?"] * N_TOTAL
            for start in range(align, N_TOTAL - 2, 3):
                cvec = [int(ct_imap[ct_std[start + k]]) for k in range(3)]
                for r in range(3):
                    val = (Ab_26[r][0] * cvec[0] + Ab_26[r][1] * cvec[1] + Ab_26[r][2] * cvec[2] + Ab_26[r][3]) % 26
                    pt_chars[start + r] = pt_alpha[val]
            dec_str = "".join(pt_chars)
            # Verify all 24 cribs
            for pos, ch in ALL_CRIBS:
                assert dec_str[pos] == ch
            # Independent forward re-encryption check on all block-defined positions!
            A_mat = [[Ab_26[r][c] for c in range(3)] for r in range(3)]
            b_vec = [Ab_26[r][3] for r in range(3)]
            # Invert A_mat mod 26 via CRT (M_enc = A^{-1}, v_enc = -M_enc * b)
            A2 = [[A_mat[r][c] % 2 for c in range(3)] for r in range(3)]
            A13 = [[A_mat[r][c] % 13 for c in range(3)] for r in range(3)]
            def inv3(M: list[list[int]], p: int) -> list[list[int]]:
                d = shared_h3.det3_mod(M, p)
                di = 1 if p == 2 else shared_h3.INV13[d]
                a, b, c = M[0]
                e, f, g = M[1]
                h, i, j = M[2]
                cof = [
                    [(f * j - g * i) % p, (-(b * j - c * i)) % p, (b * g - c * f) % p],
                    [(-(e * j - g * h)) % p, (a * j - c * h) % p, (-(a * g - c * e)) % p],
                    [(e * i - f * h) % p, (-(a * i - b * h)) % p, (a * f - b * e) % p],
                ]
                return [[(val * di) % p for val in row] for row in cof]
            M2, M13 = inv3(A2, 2), inv3(A13, 13)
            M_enc = [[M13[r][c] if (M13[r][c] % 2 == M2[r][c]) else M13[r][c] + 13 for c in range(3)] for r in range(3)]
            v_enc = [(-sum(M_enc[r][c] * b_vec[c] for c in range(3))) % 26 for r in range(3)]
            re_ct, _ = one_h3.encrypt_dissimilar_hill3(dec_str, pt_alpha, ct_alpha, M_enc, v_enc, align)
            assert all(re_ct[i] == ct_str[i] for i in defined_pos), "Forward re-encryption check failed!"
            decs.append(dec_str)

    return True, True, {
        "align": align,
        "pt_idx": pt_idx,
        "ct_idx": ct_idx,
        "pt_rep_word": rep_words[pt_idx],
        "ct_rep_word": rep_words[ct_idx],
        "pt_alphabet": pt_alpha,
        "ct_alphabet": ct_alpha,
        "n_invertible_Ab_solutions": len(decs),
        "decrypted_block_defined_solutions": decs,
    }


def run_exact_signature_join_sweep(
    ct_str: str,
    inv_maps: np.ndarray,
    alphabets: list[str],
    rep_words: list[str],
    sculpt_ids: list[int],
    catalog_ids: list[int],
    return_gf2_pairs_for_oracle: bool = False,
) -> dict[str, Any]:
    """Exact signature-join sweep over all newly tested (PT, CT, align) triples.

    Role A: PT in sculpt_ids, CT in catalog_ids, CT != PT
    Role B: CT in sculpt_ids, PT in catalog_ids \ sculpt_ids (dedupes S x S already in Role A)
    """
    ct_std = np.array([ord(c) - 65 for c in ct_str], dtype=np.uint8)
    sculpt_set = set(sculpt_ids)
    non_sculpt_cat = [i for i in catalog_ids if i not in sculpt_set]
    cat_arr = np.array(catalog_ids, dtype=np.int32)
    non_sculpt_arr = np.array(non_sculpt_cat, dtype=np.int32)
    sculpt_arr = np.array(sculpt_ids, dtype=np.int32)

    per_align = {}
    witnesses = []
    gf2_pairs_all = set() if return_gf2_pairs_for_oracle else None

    tot_gf2_a = tot_gf2_b = 0
    tot_gf13_r0 = tot_gf13_all3 = tot_inv = 0

    for align in (0, 1, 2):
        by_row, ct_letters, l2b = build_row_specs_with_ct_letters(ct_std, align)
        k0, k1, k2 = len(by_row[0]), len(by_row[1]), len(by_row[2])

        # Helper to compute packed row parity masks (y0, y1, y2) vectorized for a subset of alphabet IDs
        def pack_pt_parities(id_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            sub = inv_maps[id_arr]  # (K, 26)
            outs = []
            for r in range(3):
                acc = np.zeros(len(id_arr), dtype=np.uint32)
                for i, (_, _, _, pch) in enumerate(by_row[r]):
                    acc |= (sub[:, pch].astype(np.uint32) & 1) << i
                outs.append(acc)
            return outs[0], outs[1], outs[2]

        # Helper to compute packed CT crib-letter parity signature vectorized
        def pack_ct_sigs(id_arr: np.ndarray) -> np.ndarray:
            sub = inv_maps[id_arr]
            acc = np.zeros(len(id_arr), dtype=np.uint32)
            for bit_i, ch in enumerate(ct_letters):
                acc |= (sub[:, ch].astype(np.uint32) & 1) << bit_i
            return acc

        # --- ROLE A: PT in sculpt_ids, CT in catalog_ids, CT != PT ---
        sy0, sy1, sy2 = pack_pt_parities(sculpt_arr)
        pt_masks = [defaultdict(int), defaultdict(int), defaultdict(int)]
        for j in range(len(sculpt_ids)):
            bit_j = 1 << j
            pt_masks[0][int(sy0[j])] |= bit_j
            pt_masks[1][int(sy1[j])] |= bit_j
            pt_masks[2][int(sy2[j])] |= bit_j

        ct_sigs_cat = pack_ct_sigs(cat_arr)
        sig_to_ct_ids: dict[int, list[int]] = defaultdict(list)
        for pos_i, sig in enumerate(ct_sigs_cat.tolist()):
            sig_to_ct_ids[sig].append(int(cat_arr[pos_i]))

        gf2_a = 0
        for sig, ct_group in sig_to_ct_ids.items():
            C0, C1, C2 = compute_ct_colspaces_from_bits(sig, by_row, ct_std, l2b)
            m0 = 0
            pm0 = pt_masks[0]
            for v in C0:
                m0 |= pm0.get(v, 0)
            if not m0:
                continue
            m1 = 0
            pm1 = pt_masks[1]
            for v in C1:
                m1 |= pm1.get(v, 0)
            m01 = m0 & m1
            if not m01:
                continue
            m2 = 0
            pm2 = pt_masks[2]
            for v in C2:
                m2 |= pm2.get(v, 0)
            m012 = m01 & m2
            if not m012:
                continue
            # Extract matching sculpture PT indices
            tmp = m012
            while tmp:
                lsb = tmp & -tmp
                j = lsb.bit_length() - 1
                tmp ^= lsb
                pt_id = sculpt_ids[j]
                for ct_id in ct_group:
                    if ct_id == pt_id:
                        continue
                    gf2_a += 1
                    if gf2_pairs_all is not None:
                        gf2_pairs_all.add((align, pt_id, ct_id))
                    r0_ok, all3_ok, wit = check_gf13_and_invertible_witness(
                        ct_str, ct_std, pt_id, ct_id, align, by_row, inv_maps, alphabets, rep_words
                    )
                    if r0_ok:
                        tot_gf13_r0 += 1
                    if all3_ok:
                        tot_gf13_all3 += 1
                    if wit is not None:
                        tot_inv += 1
                        witnesses.append({**wit, "role": "RoleA_PT_sculpt"})

        # --- ROLE B: CT in sculpt_ids, PT in non_sculpt_cat ---
        ny0, ny1, ny2 = pack_pt_parities(non_sculpt_arr)
        # Pack into single 24-bit int
        ny_all = (ny0 << (k1 + k2)) | (ny1 << k2) | ny2
        pt_by_y2: dict[int, list[int]] = defaultdict(list)
        for pos_i, yv in enumerate(ny_all.tolist()):
            pt_by_y2[yv].append(int(non_sculpt_arr[pos_i]))

        ct_sigs_sculpt = pack_ct_sigs(sculpt_arr)
        gf2_b = 0
        for s_pos, sig in enumerate(ct_sigs_sculpt.tolist()):
            ct_id = sculpt_ids[s_pos]
            C0, C1, C2 = compute_ct_colspaces_from_bits(sig, by_row, ct_std, l2b)
            sh0 = k1 + k2
            for v0 in C0:
                base0 = v0 << sh0
                for v1 in C1:
                    base01 = base0 | (v1 << k2)
                    for v2 in C2:
                        pts = pt_by_y2.get(base01 | v2)
                        if pts is None:
                            continue
                        for pt_id in pts:
                            gf2_b += 1
                            if gf2_pairs_all is not None:
                                gf2_pairs_all.add((align, pt_id, ct_id))
                            r0_ok, all3_ok, wit = check_gf13_and_invertible_witness(
                                ct_str, ct_std, pt_id, ct_id, align, by_row, inv_maps, alphabets, rep_words
                            )
                            if r0_ok:
                                tot_gf13_r0 += 1
                            if all3_ok:
                                tot_gf13_all3 += 1
                            if wit is not None:
                                tot_inv += 1
                                witnesses.append({**wit, "role": "RoleB_CT_sculpt"})

        tot_gf2_a += gf2_a
        tot_gf2_b += gf2_b
        per_align[f"align_{align}"] = {
            "unique_ct_parity_sigs_in_catalog": len(sig_to_ct_ids),
            "role_a_gf2_survivors": gf2_a,
            "role_b_gf2_survivors": gf2_b,
            "total_gf2_survivors": gf2_a + gf2_b,
        }

    out = {
        "role_a_gf2_total": tot_gf2_a,
        "role_b_gf2_total": tot_gf2_b,
        "gf2_total": tot_gf2_a + tot_gf2_b,
        "gf13_row0_survivors": tot_gf13_r0,
        "gf13_all3_survivors": tot_gf13_all3,
        "invertible_z26_witnesses_total": tot_inv,
        "per_align": per_align,
        "witnesses": witnesses,
    }
    if return_gf2_pairs_for_oracle:
        out["_oracle_gf2_pairs"] = gf2_pairs_all
    return out


def verify_pruning_against_small_oracle(
    inv_maps: np.ndarray,
    alphabets: list[str],
    rep_words: list[str],
    sculpt_ids: list[int],
    catalog_ids: list[int],
) -> dict[str, Any]:
    """Exhaustive small-catalog oracle (10 sculpture x 40 catalog x 3 aligns) verifying 0 false negatives."""
    s_small = sculpt_ids[:10]
    s_small_set = set(s_small)
    c_small = s_small + [i for i in catalog_ids if i not in s_small_set][:30]  # 40 total

    # Run signature-join on Real K4 over small catalog
    sig_res = run_exact_signature_join_sweep(
        K4_CIPHERTEXT, inv_maps, alphabets, rep_words, s_small, c_small, return_gf2_pairs_for_oracle=True
    )
    sig_pairs = sig_res["_oracle_gf2_pairs"]

    # Independent brute-force per-pair GF(2) check over the exact same ordered pairs!
    ct_std = np.array([ord(c) - 65 for c in K4_CIPHERTEXT], dtype=np.uint8)
    bf_pairs = set()
    ordered_pairs = (
        [(p, c) for p in s_small for c in c_small if p != c]
        + [(p, c) for c in s_small for p in c_small if p not in s_small_set]
    )
    for align in (0, 1, 2):
        by_row = shared_h3.get_row_equations_spec(ALL_CRIBS, align)
        for pt_id, ct_id in ordered_pairs:
            pt_imap = inv_maps[pt_id]
            ct_imap = inv_maps[ct_id]
            ok_all = True
            for r in range(3):
                X2 = [[int(ct_imap[ct_std[c0]]) & 1, int(ct_imap[ct_std[c1]]) & 1, int(ct_imap[ct_std[c2]]) & 1, 1]
                      for c0, c1, c2, _ in by_row[r]]
                y2 = [int(pt_imap[pch]) & 1 for _, _, _, pch in by_row[r]]
                ok, _, _ = shared_h3.solve_linear_system_mod_p(X2, y2, 2)
                if not ok:
                    ok_all = False
                    break
            if ok_all:
                bf_pairs.add((align, pt_id, ct_id))

    assert sig_pairs == bf_pairs, f"Oracle mismatch! sig={len(sig_pairs)} vs bf={len(bf_pairs)}"
    return {
        "small_sculpt_count": len(s_small),
        "small_catalog_count": len(c_small),
        "ordered_pairs_checked_per_align": len(ordered_pairs),
        "total_settings_checked": 3 * len(ordered_pairs),
        "bf_gf2_survivors": len(bf_pairs),
        "sig_join_gf2_survivors": len(sig_pairs),
        "discrepancies": len(sig_pairs ^ bf_pairs),
        "passed": True,
    }


def run_blind_planted_positives(
    inv_maps: np.ndarray,
    alphabets: list[str],
    rep_words: list[str],
    sculpt_ids: list[int],
    catalog_ids: list[int],
) -> dict[str, Any]:
    """Run 6 blind dissimilar-key planted English positives through the EXACT 62.2M-setting search."""
    rng = random.Random(PLANTED_SEED)
    raw = (CORPUS_DIR / "pg103.txt").read_text(encoding="utf-8", errors="ignore").upper()
    prose = re.sub(r"[^A-Z]", "", raw)
    sculpt_set = set(sculpt_ids)
    non_sculpt = [i for i in catalog_ids if i not in sculpt_set]

    cases = []
    for c_idx in range(6):
        align = c_idx % 3
        role = "RoleA_PT_sculpt" if c_idx < 3 else "RoleB_CT_sculpt"
        if role == "RoleA_PT_sculpt":
            pt_id = rng.choice(sculpt_ids)
            ct_id = rng.choice(non_sculpt)
        else:
            ct_id = rng.choice(sculpt_ids)
            pt_id = rng.choice(non_sculpt)

        pt_alpha = alphabets[pt_id]
        ct_alpha = alphabets[ct_id]
        off = 40000 + c_idx * 700
        pt_list = list(prose[off : off + N_TOTAL])
        for pos, ch in ALL_CRIBS:
            pt_list[pos] = ch
        pt_true = "".join(pt_list)

        M_enc = shared_h3.random_gl3_z26(rng)
        v_enc = [rng.randrange(26) for _ in range(3)]
        ct_syn, undef_pos = one_h3.encrypt_dissimilar_hill3(pt_true, pt_alpha, ct_alpha, M_enc, v_enc, align)

        # Blind search over ALL 62,219,898 settings (true pair unknown to solver!)
        t_c = time.perf_counter()
        sw = run_exact_signature_join_sweep(ct_syn, inv_maps, alphabets, rep_words, sculpt_ids, catalog_ids)
        el = round(time.perf_counter() - t_c, 2)

        defined_pos = one_h3.block_defined_indices(align)
        hidden_pos = [p for p in defined_pos if p not in {pos for pos, _ in ALL_CRIBS}]
        true_pair_found = False
        hidden_exact_recovered = False
        distinct_hidden_plaintexts = set()
        for w in sw["witnesses"]:
            for dec in w["decrypted_block_defined_solutions"]:
                distinct_hidden_plaintexts.add(dec)
                if w["align"] == align and w["pt_idx"] == pt_id and w["ct_idx"] == ct_id:
                    true_pair_found = True
                    if all(dec[p] == pt_true[p] for p in hidden_pos):
                        hidden_exact_recovered = True
        assert true_pair_found and hidden_exact_recovered, f"Blind planted failed on case {c_idx}!"

        cases.append({
            "case_id": c_idx + 1,
            "role": role,
            "align": align,
            "true_pt_rep": rep_words[pt_id],
            "true_ct_rep": rep_words[ct_id],
            "elapsed_sec": el,
            "gf2_survivors_in_62M": sw["gf2_total"],
            "total_witness_pairs_in_62M": sw["invertible_z26_witnesses_total"],
            "distinct_block_plaintexts_returned": len(distinct_hidden_plaintexts),
            "true_hidden_english_recovered": hidden_exact_recovered,
            "n_hidden_defined_chars": len(hidden_pos),
        })

    return {
        "n_planted": len(cases),
        "hidden_truth_recovered_count": sum(1 for c in cases if c["true_hidden_english_recovered"]),
        "mean_witness_pairs_in_62M": round(float(np.mean([c["total_witness_pairs_in_62M"] for c in cases])), 2),
        "mean_distinct_plaintexts": round(float(np.mean([c["distinct_block_plaintexts_returned"] for c in cases])), 2),
        "cases": cases,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/5] Freezing Canonical Sculpture x Dictionary Manifest ===", flush=True)
    alphabets, rep_words, inv_maps = shared_h3.build_deduped_alphabets()
    alpha_sha = hashlib.sha256("\n".join(alphabets).encode("ascii")).hexdigest()[:16]
    a2i = {a: i for i, a in enumerate(alphabets)}

    sculpt_map: dict[str, str] = {}
    for w in shared_h3.SCULPTURE_WORDS:
        a = make_keyed_alphabet(w)
        if a not in sculpt_map:
            sculpt_map[a] = w

    kry_idx = a2i[KRYPTOS_ALPHABET]
    sculpt_ids_active = sorted(a2i[a] for a in sculpt_map if a != KRYPTOS_ALPHABET)
    catalog_ids_active = [i for i in range(len(alphabets)) if i != kry_idx]

    S = len(sculpt_ids_active)      # 78
    N_cat = len(catalog_ids_active) # 132,988
    n_role_a = S * (N_cat - 1)      # 10,372,986
    n_role_b = S * (N_cat - S)      # 10,366,980
    n_pairs_new = n_role_a + n_role_b  # 20,739,966

    manifest = {
        "experiment": "hill3_sculpture_dictionary_pairs",
        "catalog_source": "Identical 132,989 deduped ENABLE1+sculpture keyword-mixed catalog from hill3_keyword_prediction",
        "catalog_alphabets_sha256": alpha_sha,
        "sculpture_source": "Canonical 80-word SCULPTURE_WORDS list from experiments/hill3_keyword_prediction/run_hill3_keyword_prediction.py",
        "sculpture_raw_words": len(shared_h3.SCULPTURE_WORDS),
        "sculpture_unique_alphabets": len(sculpt_map),
        "sculpture_active_excl_KRYPTOS": S,
        "sculpture_active_rep_words": [rep_words[i] for i in sculpt_ids_active],
        "counts_accounting": {
            "raw_both_roles_x3_aligns": len(sculpt_map) * len(alphabets) * 2 * 3,
            "deduped_S_x_S_x3_aligns": len(sculpt_map) * len(sculpt_map) * 3,
            "excluded_diagonal_prior_hill3_keyword_prediction": len(sculpt_map) * 3,
            "excluded_prior_KRYPTOS_either_side_hill3_one_fixed": 2 * (len(alphabets) - 1) * 3,
            "newly_tested_role_a_PT_sculpt_x3_aligns": n_role_a * 3,
            "newly_tested_role_b_CT_sculpt_deduped_x3_aligns": n_role_b * 3,
            "newly_tested_total_ordered_pairs": n_pairs_new,
            "newly_tested_total_settings": n_pairs_new * 3,
            "unknown_within_primary_scope": 0,
            "outside_primary_scope": "Full dictionary x dictionary Cartesian product (132,989^2) and arbitrary 26! x 26! permutations remain outside this frozen primary set.",
        },
    }
    man_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "dataset_manifest.json").write_bytes(man_bytes)
    man_sha = hashlib.sha256(man_bytes).hexdigest()[:16]
    print(f"  Frozen dataset_manifest.json (sha256={man_sha}): {n_pairs_new:,d} pairs x 3 = {n_pairs_new*3:,d} newly tested settings", flush=True)

    print("\n=== [2/5] Verifying Exact Signature-Join Pruning Against Exhaustive Small-Catalog Oracle ===", flush=True)
    oracle = verify_pruning_against_small_oracle(inv_maps, alphabets, rep_words, sculpt_ids_active, catalog_ids_active)
    assert oracle["passed"] and oracle["discrepancies"] == 0
    print(f"  Oracle PASSED: {oracle['total_settings_checked']} settings, bf={oracle['bf_gf2_survivors']} == sig_join={oracle['sig_join_gf2_survivors']} (discrepancies=0)", flush=True)

    print("\n=== [3/5] Running 6 Blind Dissimilar-Key Planted English Positives (Full 62.2M Search) ===", flush=True)
    t_pl = time.perf_counter()
    planted = run_blind_planted_positives(inv_maps, alphabets, rep_words, sculpt_ids_active, catalog_ids_active)
    print(
        f"  Planted gate PASSED {planted['hidden_truth_recovered_count']}/6 in {time.perf_counter()-t_pl:.2f}s | "
        f"mean witness pairs={planted['mean_witness_pairs_in_62M']}, mean distinct plaintexts={planted['mean_distinct_plaintexts']}",
        flush=True,
    )

    print("\n=== [4/5] Running Exhaustive Real K4 Sweep Across All 62,219,898 Settings ===", flush=True)
    t_k4 = time.perf_counter()
    k4_res = run_exact_signature_join_sweep(K4_CIPHERTEXT, inv_maps, alphabets, rep_words, sculpt_ids_active, catalog_ids_active)
    k4_el = round(time.perf_counter() - t_k4, 2)
    print(
        f"  Real K4 finished in {k4_el}s: GF(2)={k4_res['gf2_total']:,d} "
        f"(RoleA={k4_res['role_a_gf2_total']:,d}, RoleB={k4_res['role_b_gf2_total']:,d}) -> "
        f"GF(13) row0={k4_res['gf13_row0_survivors']} -> GF(13) all3={k4_res['gf13_all3_survivors']} -> "
        f"invertible Z_26 witnesses={k4_res['invertible_z26_witnesses_total']}",
        flush=True,
    )

    print(f"\n=== [5/5] Running B={B_SHUFFLES} Matched Composition-Preserving Shuffle Controls (Full 62.2M Search Each) ===", flush=True)
    t_sh = time.perf_counter()
    rng = np.random.default_rng(SHUFFLE_SEED)
    k4_chars = np.array(list(K4_CIPHERTEXT))
    shuf_gf2, shuf_r0, shuf_all3, shuf_wit = [], [], [], []
    for b in range(B_SHUFFLES):
        shuf_str = "".join(rng.permutation(k4_chars))
        rb = run_exact_signature_join_sweep(shuf_str, inv_maps, alphabets, rep_words, sculpt_ids_active, catalog_ids_active)
        shuf_gf2.append(rb["gf2_total"])
        shuf_r0.append(rb["gf13_row0_survivors"])
        shuf_all3.append(rb["gf13_all3_survivors"])
        shuf_wit.append(rb["invertible_z26_witnesses_total"])
        print(f"    Shuffle {b+1}/{B_SHUFFLES}: GF(2)={rb['gf2_total']:,d}, GF13_r0={rb['gf13_row0_survivors']}, witnesses={rb['invertible_z26_witnesses_total']}", flush=True)

    neg_ctrl = {
        "B_shuffles": B_SHUFFLES,
        "seed": SHUFFLE_SEED,
        "elapsed_sec": round(time.perf_counter() - t_sh, 2),
        "gf2_mean": round(float(np.mean(shuf_gf2)), 1),
        "gf13_row0_total": int(sum(shuf_r0)),
        "gf13_all3_total": int(sum(shuf_all3)),
        "false_completions_total": int(sum(shuf_wit)),
        "per_shuffle_gf2": shuf_gf2,
        "per_shuffle_witnesses": shuf_wit,
    }

    tot_wit = k4_res["invertible_z26_witnesses_total"]
    payload = {
        "experiment": "hill3_sculpture_dictionary_pairs",
        "dataset_manifest_sha256": man_sha,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "counts_accounting": manifest["counts_accounting"],
        "small_catalog_oracle_verification": oracle,
        "blind_planted_english_positives": planted,
        "k4_exhaustive_primary_sweep": {**k4_res, "elapsed_sec": k4_el},
        "matched_shuffle_controls": neg_ctrl,
        "true_new_plaintext_recovered": 0 if tot_wit == 0 else "CHECK_WITNESSES",
        "conditional_plaintext_recovered": 0 if tot_wit == 0 else "CHECK_WITNESSES",
        "bounded_status": "EXACT_ZERO_BOUNDED_PROOF" if tot_wit == 0 else "WITNESS_FOUND",
    }
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "results.json").write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"\n=== DONE in {payload['total_elapsed_sec']}s | status={payload['bounded_status']} | recovered={payload['true_new_plaintext_recovered']} (results.json sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
