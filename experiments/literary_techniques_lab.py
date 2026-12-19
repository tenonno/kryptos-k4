"""Literary & Paper-and-Pencil Techniques Lab for Kryptos K4.

Tests 5 human-executable, literary/structural hypotheses that sit outside
standard single-layer and basic 2-stage classical cryptanalysis:

  Exp 1: Linguistic Masking (local block/pair/vowel-consonant/reverse pre-ops
         AND sparse nulls 1..3 combined with columnar transposition) x periodic Sub
  Exp 2: Sandwich Transposition (Trans1 -> Sub -> Trans2) using K3-style
         rotations, columnar transpositions, and keyword permutations
  Exp 3: Sculpture Right-Tableau Non-Standard Strip Slides x Transposition
  Exp 4: Alexanderplatz Weltzeituhr Irregular Stepping (city-length / timezone
         interrupted keys, last-letter / multi-column acrostics, city streams x trans)
  Exp 5: "What's the point?" Compass-Point & 2D-Vector Geometric Route
         Transpositions (32-point / ENE vectors / mod-97 strides / spirals) x Sub

All evaluations track:
  - exact crib match count (out of 24)
  - cross-validation score (keys fitted on EASTNORTHEAST predicting BERLINCLOCK, /11)
  - Index of Coincidence (IoC) and English monogram log-likelihood
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import ENGLISH_FREQ, index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
E_MASK = CRIB_POS < 40   # 13 chars: EASTNORTHEAST
B_MASK = CRIB_POS >= 40  # 11 chars: BERLINCLOCK

ALPHAS = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")

KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
    "WELTZEITUHR", "ALEXANDERPLATZ", "EASTNORTHEAST", "POINT", "COMPASS",
    "SHADOW", "LIGHT", "IQLUSION", "ILLUSION", "LAYERTWO", "LODESTONE",
    "MAGNETIC", "LANGLEY", "SANBORN", "SCHEIDT", "CARTER", "TUTANKHAMEN",
    "YAR", "NORTH", "EAST", "AZIMUTH", "MERIDIAN", "DEGREES", "SIXPOINTS",
]

# Historical 1969-1990 Weltzeituhr 24 time-zone representative German city names
WELTZEITUHR_CITIES_24 = [
    "BERLIN", "KAIRO", "MOSKAU", "BAKU", "KARATSCHI", "OMSK",
    "BANGKOK", "PEKING", "TOKIO", "SYDNEY", "MAGADAN", "WELLINGTON",
    "APIA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO", "DENVER", "MEXIKO",
    "NEWYORK", "CARACAS", "RIODEJANEIRO", "FERNANDODENORONHA", "AZOREN", "LONDON",
]


# ---------------------------------------------------------------------------
# Fast vectorized periodic crib scorer for an arbitrary permutation
# ---------------------------------------------------------------------------

def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def columnar_perm(n: int, col_order: list[int]) -> list[int]:
    """Return perm such that out[i] = inp[perm[i]] (write by rows, read by col_order)."""
    w = len(col_order)
    rows = (n + w - 1) // w
    perm: list[int] = []
    for col in col_order:
        for r in range(rows):
            idx = r * w + col
            if idx < n:
                perm.append(idx)
    return perm


def keyword_col_order(keyword: str) -> list[int]:
    indexed = sorted((ch, i) for i, ch in enumerate(keyword.upper()))
    return [i for _, i in indexed]


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


def eval_perm_periodic(
    perm: list[int],
    periods: range,
    order: str = "both",  # "sub_trans", "trans_sub", "both"
) -> dict:
    """Evaluate a 97-char permutation against periodic Vig/Beau/VBeau on STD & KRY.

    Conventions:
      - trans_sub: CT = Sub(Trans(PT)), so Trans(PT) = Sub^-1(CT), PT[i] = Sub^-1(CT)[inv[i]]
        Actually we test both perm and inv_perm as mapping from PT index -> CT index:
        If PT[j] maps to CT[pos_ct[j]]:
          - When Sub is OUTER (after Trans): key index is pos_ct[j] % p
          - When Sub is INNER (before Trans): key index is j % p
    """
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}
    pos_ct = np.array(perm, dtype=np.int32)
    crib_ct_pos = pos_ct[CRIB_POS]
    eval_count = 0

    key_pos_options = []
    if order in ("trans_sub", "both"):
        key_pos_options.append(("T->S", crib_ct_pos, np.arange(N, dtype=np.int32)))
    if order in ("sub_trans", "both"):
        key_pos_options.append(("S->T", CRIB_POS, None))

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_at_crib = ct_all[crib_ct_pos]
        pt_at_crib = PT_CRIB_NUM[alpha_name]

        for mode in MODES:
            if mode == "vig":
                req_k = (ct_at_crib - pt_at_crib) % 26
            elif mode == "beau":
                req_k = (ct_at_crib + pt_at_crib) % 26
            else:
                req_k = (pt_at_crib - ct_at_crib) % 26

            for tag, kpos_crib, _ in key_pos_options:
                for p in periods:
                    eval_count += 1
                    residues = kpos_crib % p
                    # Fit key by majority vote on all 24 cribs
                    total_match = 0
                    key = np.zeros(p, dtype=np.int16)
                    for r in range(p):
                        mask = residues == r
                        if not np.any(mask):
                            continue
                        vals = req_k[mask]
                        # fast mode via bincount
                        bc = np.bincount(vals, minlength=26)
                        kv = int(np.argmax(bc))
                        key[r] = kv
                        total_match += int(bc[kv])

                    if total_match >= best["matches"]:
                        # Compute strict CV: fit on EASTNORTHEAST only, test on BERLINCLOCK
                        cv_key = np.full(p, -1, dtype=np.int16)
                        for r in range(p):
                            m_e = (residues == r) & E_MASK
                            if np.any(m_e):
                                bc = np.bincount(req_k[m_e], minlength=26)
                                cv_key[r] = int(np.argmax(bc))
                        cv_hits = 0
                        for idx_c in range(24):
                            if B_MASK[idx_c]:
                                rk = cv_key[residues[idx_c]]
                                if rk != -1 and rk == req_k[idx_c]:
                                    cv_hits += 1

                        # Only reconstruct full plaintext when interesting (>=17 or new best)
                        if total_match > best["matches"] or (total_match == best["matches"] and cv_hits > best["cv"]):
                            if tag == "T->S":
                                mid = decrypt_array(ct_all, key, mode)
                                pt_arr = mid[pos_ct]
                            else:
                                # S->T: PT[j] decrypted from CT[pos_ct[j]] using key[j % p]
                                ks = key[np.arange(N) % p]
                                ct_reord = ct_all[pos_ct]
                                if mode == "vig":
                                    pt_arr = (ct_reord - ks) % 26
                                elif mode == "beau":
                                    pt_arr = (ks - ct_reord) % 26
                                else:
                                    pt_arr = (ct_reord + ks) % 26
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            ioc = index_of_coincidence(pt_str)
                            ll = monogram_log_likelihood(pt_str)
                            best = {
                                "matches": total_match,
                                "cv": cv_hits,
                                "ioc": round(ioc, 5),
                                "ll": round(ll, 4),
                                "meta": f"{alpha_name}/{mode}/{tag}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }
    best["evals"] = eval_count
    return best


# ---------------------------------------------------------------------------
# Exp 1: Linguistic Masking (local transforms + sparse nulls x columnar)
# ---------------------------------------------------------------------------

def run_exp1() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best_local = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    # Part 1A: Local structural / linguistic pre-processing permutations
    local_perms: list[tuple[str, list[int]]] = []
    # Reverse whole text
    local_perms.append(("reverse_all", list(range(N - 1, -1, -1))))
    # Block reversals k=2..12 with phase 0..k-1
    for k in range(2, 13):
        for ph in range(k):
            p = list(range(N))
            idx = ph
            while idx + k <= N:
                p[idx : idx + k] = reversed(p[idx : idx + k])
                idx += k
            local_perms.append((f"block_rev_k{k}_ph{ph}", p))
    # Pair/block cyclic shifts k=2..8
    for k in range(2, 9):
        for sh in range(1, k):
            p = list(range(N))
            for idx in range(0, N - k + 1, k):
                blk = p[idx : idx + k]
                p[idx : idx + k] = blk[sh:] + blk[:sh]
            local_perms.append((f"block_rot_k{k}_sh{sh}", p))
    # Even-odd / stride-k interleaving (e.g., split into k rails and concat)
    for k in range(2, 14):
        p = [i for r in range(k) for i in range(r, N, k)]
        local_perms.append((f"interleave_k{k}", p))
        local_perms.append((f"interleave_inv_k{k}", invert_perm(p)))
    # Split halves & swap / reverse halves
    for cut in range(10, 88, 3):
        local_perms.append((f"swap_cut{cut}", list(range(cut, N)) + list(range(0, cut))))
        local_perms.append((f"rev_halves_cut{cut}", list(range(cut - 1, -1, -1)) + list(range(N - 1, cut - 1, -1))))

    for name, perm in local_perms:
        res = eval_perm_periodic(perm, range(1, 13), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best_local["matches"], best_local["cv"], best_local["ioc"]):
            best_local = {**res, "transform": name}

    # Part 1B: Sparse Nulls (1..3 nulls in ciphertext, i.e., plaintext length 94..96)
    # combined with columnar transpositions (keyword-based + w=3..6)
    best_null = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}
    null_col_orders: list[tuple[str, list[int]]] = []
    for kw in KEYWORDS[:18]:
        if 3 <= len(kw) <= 13:
            null_col_orders.append((f"kw:{kw}", keyword_col_order(kw)))
    for w in (3, 4, 5):
        for co in itertools.permutations(range(w)):
            null_col_orders.append((f"w{w}:{''.join(map(str, co))}", list(co)))

    # Test removing 1 or 2 nulls from outside cribs (slots A/B/C) -> shifts crib positions!
    # If 1 null is inserted in Slot A (before 21), all cribs shift +1; in Slot B (34..62), BERLINCLOCK shifts +1.
    # For ciphertext-side null removal (before decryption): drop 1..2 positions from CT, test against 95..96-char columnar
    # Keep fast: test key structural null positions (first, last, ?-adjacent, double-letter positions, slot boundaries)
    candidate_null_sets = (
        [(i,) for i in [0, 1, 2, 3, 20, 34, 62, 74, 95, 96]]
        + [(0, 96), (0, 1), (95, 96), (20, 34), (34, 74), (62, 74), (3, 96), (18, 19), (42, 43), (46, 47)]
    )
    for null_pos in candidate_null_sets:
        null_set = set(null_pos)
        kept_ct_idx = [i for i in range(N) if i not in null_set]
        m = len(kept_ct_idx)
        # Map crib positions assuming nulls were inserted in CT (or in PT slots A/B/C)
        # Shift crib positions according to how many nulls precede them
        shifted_crib_pos = []
        valid = True
        for cp in CRIB_POS:
            if cp in null_set:
                valid = False
                break
            shift = sum(1 for np_i in null_pos if np_i < cp)
            shifted_crib_pos.append(int(cp) - shift)
        if not valid:
            continue
        sc_arr = np.array(shifted_crib_pos, dtype=np.int32)

        for cname, co in null_col_orders:
            cperm = columnar_perm(m, co)
            for direction, p_use in (("fwd", cperm), ("inv", invert_perm(cperm))):
                # Map PT index -> original 97-char CT index
                ct_mapped = np.array([kept_ct_idx[p_use[j]] for j in range(m)], dtype=np.int32)
                crib_ct_idx = ct_mapped[sc_arr]
                for alpha_name, alpha in ALPHAS.items():
                    ct_c = CT_NUM[alpha_name][crib_ct_idx]
                    pt_c = PT_CRIB_NUM[alpha_name]
                    for mode in MODES:
                        if mode == "vig":
                            req_k = (ct_c - pt_c) % 26
                        elif mode == "beau":
                            req_k = (ct_c + pt_c) % 26
                        else:
                            req_k = (pt_c - ct_c) % 26
                        for p in range(2, 11):
                            total_evals += 1
                            residues = sc_arr % p
                            hits = 0
                            for r in range(p):
                                mask = residues == r
                                if np.any(mask):
                                    hits += int(np.max(np.bincount(req_k[mask], minlength=26)))
                            if hits > best_null["matches"]:
                                best_null = {
                                    "matches": hits,
                                    "nulls": list(null_pos),
                                    "col": f"{cname}/{direction}",
                                    "meta": f"{alpha_name}/{mode}/p={p}",
                                }

    return {
        "name": "Exp 1: Linguistic Masking & Sparse Nulls x Transposition",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_local": best_local,
        "best_null": best_null,
    }


# ---------------------------------------------------------------------------
# Exp 2: Sandwich Transposition (Trans1 -> Sub -> Trans2)
# ---------------------------------------------------------------------------

def k3_rot_perm(n: int, rows: int, cols: int, cw: bool = True) -> list[int]:
    """90-degree matrix rotation permutation on first rows*cols chars (or padded)."""
    # Place 0..n-1 into rows x cols (padding with -1), rotate, read non-negative
    grid = [[-1] * cols for _ in range(rows)]
    for i in range(n):
        grid[i // cols][i % cols] = i
    if cw:
        rot = [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]
    else:
        rot = [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]
    return [cell for row in rot for cell in row if cell != -1]


def rail_fence_perm(n: int, rails: int) -> list[int]:
    buckets: list[list[int]] = [[] for _ in range(rails)]
    r, step = 0, 1
    for i in range(n):
        buckets[r].append(i)
        if r == 0:
            step = 1
        elif r == rails - 1:
            step = -1
        r += step
    return [i for b in buckets for i in b]


def run_exp2() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    # Build a rich library of human-executable base transpositions
    base_trans: list[tuple[str, list[int]]] = []
    # Keyword columnar transpositions
    for kw in KEYWORDS[:20]:
        if 3 <= len(kw) <= 13:
            p = columnar_perm(N, keyword_col_order(kw))
            base_trans.append((f"col_{kw}", p))
            base_trans.append((f"col_{kw}_inv", invert_perm(p)))
    # K3-style matrix rotations (near 97: 10x10, 7x14, 14x7, 4x25, 8x13, 9x11, 11x9, 12x9, 6x17)
    for r, c in [(10, 10), (7, 14), (14, 7), (4, 25), (25, 4), (8, 13), (13, 8), (9, 11), (11, 9), (6, 17), (17, 6)]:
        base_trans.append((f"rotCW_{r}x{c}", k3_rot_perm(N, r, c, cw=True)))
        base_trans.append((f"rotCCW_{r}x{c}", k3_rot_perm(N, r, c, cw=False)))
    # Rail fence 2..7 + reverse
    for rails in range(2, 8):
        base_trans.append((f"rail_{rails}", rail_fence_perm(N, rails)))
    base_trans.append(("reverse", list(range(N - 1, -1, -1))))

    # Sandwich: CT = Trans2(Sub(Trans1(PT)))
    # Let pos_mid[j] = idx of PT[j] after Trans1 (so key index = pos_mid[j] % p)
    # Let pos_ct[j]  = idx of PT[j] after Trans2(Trans1)
    # To keep runtime snappy (~10-20s), combine all pairs among top 45 distinct transpositions
    # Deduplicate by tuple
    seen = set()
    uniq_trans: list[tuple[str, np.ndarray]] = []
    for name, p in base_trans:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq_trans.append((name, np.array(p, dtype=np.int32)))

    # Select 42 diverse transpositions -> 42 x 42 = 1,764 sandwich pairs x 6 modes x 10 periods = 105,840
    selected = uniq_trans[:42]
    # Precompute inverse mapping: if out[k] = inp[perm[k]], then inp[j] moves to position inv[j]
    selected_inv = [(name, p, np.array(invert_perm(p.tolist()), dtype=np.int32)) for name, p in selected]

    periods = range(2, 12)
    for name1, _, inv1 in selected_inv:
        # PT[j] goes to mid position mid_pos[j] = inv1[j]
        crib_mid_pos = inv1[CRIB_POS]
        for name2, _, inv2 in selected_inv:
            # mid[m] goes to CT position inv2[m]
            crib_ct_pos = inv2[crib_mid_pos]
            for alpha_name, alpha in ALPHAS.items():
                ct_c = CT_NUM[alpha_name][crib_ct_pos]
                pt_c = PT_CRIB_NUM[alpha_name]
                for mode in MODES:
                    if mode == "vig":
                        req_k = (ct_c - pt_c) % 26
                    elif mode == "beau":
                        req_k = (ct_c + pt_c) % 26
                    else:
                        req_k = (pt_c - ct_c) % 26
                    for p in periods:
                        total_evals += 1
                        res_mod = crib_mid_pos % p
                        hits = 0
                        for r in range(p):
                            mask = res_mod == r
                            if np.any(mask):
                                hits += int(np.max(np.bincount(req_k[mask], minlength=26)))
                        if hits >= max(best["matches"], 19):
                            # Strict CV
                            cv_key = np.full(p, -1, dtype=np.int16)
                            key = np.zeros(p, dtype=np.int16)
                            for r in range(p):
                                mask = res_mod == r
                                if np.any(mask):
                                    key[r] = int(np.argmax(np.bincount(req_k[mask], minlength=26)))
                                m_e = mask & E_MASK
                                if np.any(m_e):
                                    cv_key[r] = int(np.argmax(np.bincount(req_k[m_e], minlength=26)))
                            cv_hits = sum(
                                1 for idx_c in range(24)
                                if B_MASK[idx_c] and cv_key[res_mod[idx_c]] == req_k[idx_c]
                            )
                            if (hits, cv_hits) > (best["matches"], best["cv"]):
                                # Reconstruct plaintext: mid[m] = Sub^-1(CT[inv2[m]], key[m % p]), PT[j] = mid[inv1[j]]
                                ct_at_mid = CT_NUM[alpha_name][inv2]
                                mid_pt = decrypt_array(ct_at_mid, key, mode)
                                pt_arr = mid_pt[inv1]
                                pt_str = "".join(alpha[v] for v in pt_arr)
                                best = {
                                    "matches": hits,
                                    "cv": cv_hits,
                                    "ioc": round(index_of_coincidence(pt_str), 5),
                                    "ll": round(monogram_log_likelihood(pt_str), 4),
                                    "trans1": name1,
                                    "trans2": name2,
                                    "meta": f"{alpha_name}/{mode}/p={p}",
                                    "key": "".join(alpha[v] for v in key),
                                    "sample": pt_str,
                                }

    return {
        "name": "Exp 2: Sandwich Transposition (Trans1 -> Sub -> Trans2)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 3: Sculpture Right-Tableau Non-Standard Strip Slides x Transposition
# ---------------------------------------------------------------------------

def run_exp3() -> dict:
    """Test strip-cipher models built from the KRYPTOS tableau (26 rows).

    Each strip i uses a row of the KRYPTOS tableau (shifted by row_shift[i]),
    and all strips are read at a common slide offset `off` (1..25) or progressive
    offset `(off + step * i) % 26`. Combined with a library of transpositions.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    # Build candidate strip-row selection sequences (from the 26-row right tableau)
    strip_seqs: list[tuple[str, list[int]]] = []
    k_idx = A_IDX["KRY"]
    # 1) Keyword-selected rows (including with extra-L row shift, YAR, etc.)
    for kw in KEYWORDS:
        strip_seqs.append((f"kw:{kw}", [k_idx[c] for c in kw]))
    # 2) Arithmetic progressions of tableau rows: (start + step*i) mod 26, len N
    for step in range(1, 26):
        for start in range(26):
            strip_seqs.append((f"arith_s{start}_d{step}", [(start + step * i) % 26 for i in range(N)]))
    # 3) Quadratic / triangular / Fibonacci row skips on the tableau
    fib = [0, 1]
    while len(fib) < N:
        fib.append((fib[-1] + fib[-2]) % 26)
    strip_seqs.append(("fib_rows", fib))
    strip_seqs.append(("tri_rows", [(i * (i + 1) // 2) % 26 for i in range(N)]))
    # 4) Extra-L (row 13 = N row) triggered shift: normal row, +1 after each multiple of 14 or 31
    for period in (7, 10, 14, 24, 28, 31):
        strip_seqs.append((f"row_step_p{period}", [(i // period) % 26 for i in range(N)]))

    # Transposition library (identity + keyword columnar + K3 rotations + reverse)
    trans_list: list[tuple[str, np.ndarray]] = [("identity", np.arange(N, dtype=np.int32))]
    for kw in KEYWORDS[:15]:
        if 3 <= len(kw) <= 13:
            p = columnar_perm(N, keyword_col_order(kw))
            trans_list.append((f"col_{kw}", np.array(p, dtype=np.int32)))
            trans_list.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))
    for r, c in [(10, 10), (7, 14), (14, 7), (4, 25), (9, 11)]:
        trans_list.append((f"rotCW_{r}x{c}", np.array(k3_rot_perm(N, r, c, True), dtype=np.int32)))
    trans_list.append(("reverse", np.arange(N - 1, -1, -1, dtype=np.int32)))

    # In a KRYPTOS-tableau strip cipher with row r_i and slide offset off:
    # C_i = (P_i + r_i + off) mod 26  (or Beaufort: (r_i + off - P_i) mod 26)
    # Wait: for a FIXED row sequence r_i, checking ALL 26 slide offsets `off` at once is
    # simply finding the max bin of `(ct_c - pt_c - r_c) % 26`! Super fast!
    ct_kry = CT_NUM["KRY"]
    pt_kry = PT_CRIB_NUM["KRY"]

    for tname, tperm in trans_list:
        crib_ct = ct_kry[tperm[CRIB_POS]]
        diff_vig = (crib_ct - pt_kry) % 26
        diff_beau = (crib_ct + pt_kry) % 26
        diff_vbeau = (pt_kry - crib_ct) % 26

        for sname, sseq in strip_seqs:
            m = len(sseq)
            r_crib = np.array([sseq[int(p) % m] for p in CRIB_POS], dtype=np.int16)
            for mode_name, base_d in (("vig", diff_vig), ("beau", diff_beau), ("vbeau", diff_vbeau)):
                total_evals += 26  # equivalent to checking all 26 slide offsets
                offs = (base_d - r_crib) % 26
                bc = np.bincount(offs, minlength=26)
                best_off = int(np.argmax(bc))
                hits = int(bc[best_off])
                if hits > best["matches"]:
                    # Reconstruct full plaintext
                    r_full = np.array([sseq[i % m] for i in range(N)], dtype=np.int16)
                    ks = (r_full + best_off) % 26
                    ct_re = ct_kry[tperm]
                    if mode_name == "vig":
                        pt_arr = (ct_re - ks) % 26
                    elif mode_name == "beau":
                        pt_arr = (ks - ct_re) % 26
                    else:
                        pt_arr = (ct_re + ks) % 26
                    pt_str = "".join(KRYPTOS_ALPHABET[v] for v in pt_arr)
                    best = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "ll": round(monogram_log_likelihood(pt_str), 4),
                        "strip": sname,
                        "trans": tname,
                        "meta": f"KRY/{mode_name}/off={best_off}",
                        "sample": pt_str,
                    }

    return {
        "name": "Exp 3: Sculpture Right-Tableau Strip Slides x Transposition",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 4: Weltzeituhr Irregular Stepping & City-Name Acrostics/Streams
# ---------------------------------------------------------------------------

def run_exp4() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}

    # Build city-derived keystreams (length >= 97)
    keystreams: list[tuple[str, str]] = []
    for direction, cities in [("CW", WELTZEITUHR_CITIES_24), ("CCW", list(reversed(WELTZEITUHR_CITIES_24)))]:
        for start in range(24):
            rot = cities[start:] + cities[:start]
            # 1) Full concatenated German city names
            concat = "".join(rot)
            keystreams.append((f"concat_{direction}_s{start}", (concat * 2)[:N]))
            # 2) Last-letter acrostic (24-char)
            lasts = "".join(c[-1] for c in rot)
            keystreams.append((f"last_{direction}_s{start}", (lasts * 5)[:N]))
            # 3) Second-letter acrostic
            secs = "".join(c[1] for c in rot)
            keystreams.append((f"second_{direction}_s{start}", (secs * 5)[:N]))
            # 4) Reversed each city name concatenated
            rev_c = "".join(c[::-1] for c in rot)
            keystreams.append((f"revcities_{direction}_s{start}", (rev_c * 2)[:N]))
            # 5) City-length irregular stepping: hold each keyword letter for len(city) chars,
            #    or advance key by len(city) mod 26
            lens = [len(c) for c in rot]
            # Cumulative city-length keystream
            cum = []
            acc = 0
            for i in range(N):
                acc = (acc + lens[i % 24]) % 26
                cum.append(STD_ALPHABET[acc])
            keystreams.append((f"cumlen_{direction}_s{start}", "".join(cum)))

            # 6) Interrupted key driven by city lengths (hold/reset key on each city boundary)
            for kw in ("KRYPTOS", "BERLIN", "CLOCK", "WELTZEITUHR", "EASTNORTHEAST", "PALIMPSEST", "ABSCISSA", "POINT"):
                # Reset keyword at each city boundary (lengths from Weltzeituhr)
                ks_reset = []
                idx_c = 0
                while len(ks_reset) < N:
                    clen = lens[idx_c % 24]
                    for j in range(clen):
                        if len(ks_reset) < N:
                            ks_reset.append(kw[j % len(kw)])
                    idx_c += 1
                keystreams.append((f"int_{kw}_{direction}_s{start}", "".join(ks_reset)))

                # Hold each keyword letter for `clen` steps
                ks_hold = []
                idx_c = 0
                while len(ks_hold) < N:
                    clen = lens[idx_c % 24]
                    ch = kw[idx_c % len(kw)]
                    for _ in range(clen):
                        if len(ks_hold) < N:
                            ks_hold.append(ch)
                    idx_c += 1
                keystreams.append((f"hold_{kw}_{direction}_s{start}", "".join(ks_hold)))

    # Also test combining top city streams with a small transposition set (identity + reverse + col_BERLIN/CLOCK/KRYPTOS)
    trans_list: list[tuple[str, np.ndarray]] = [("identity", np.arange(N, dtype=np.int32))]
    for kw in ("KRYPTOS", "BERLIN", "CLOCK", "POINT", "WELTZEITUHR"):
        p = columnar_perm(N, keyword_col_order(kw))
        trans_list.append((f"col_{kw}", np.array(p, dtype=np.int32)))
        trans_list.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))
    trans_list.append(("reverse", np.arange(N - 1, -1, -1, dtype=np.int32)))

    for alpha_name, alpha in ALPHAS.items():
        a_map = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        ks_arrays = [(name, np.array([a_map[c] for c in ks], dtype=np.int16)) for name, ks in keystreams]

        for tname, tperm in trans_list:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            for kname, karr in ks_arrays:
                kc = karr[CRIB_POS]
                for mode in MODES:
                    total_evals += 1
                    if mode == "vig":
                        pred = (ct_c - kc) % 26
                    elif mode == "beau":
                        pred = (kc - ct_c) % 26
                    else:
                        pred = (ct_c + kc) % 26
                    hits = int(np.sum(pred == pt_c))
                    if hits > best["matches"]:
                        pt_arr = decrypt_array(ct_re, karr, mode)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "ll": round(monogram_log_likelihood(pt_str), 4),
                            "keystream": kname,
                            "trans": tname,
                            "meta": f"{alpha_name}/{mode}",
                            "sample": pt_str,
                        }

    return {
        "name": "Exp 4: Weltzeituhr Irregular Stepping & City-Name Acrostics",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 5: "What's the point?" Compass-Point & 2D-Vector Geometric Routes x Sub
# ---------------------------------------------------------------------------

def grid_vector_perm(n: int, cols: int, dr: int, dc: int, start_r: int = 0, start_c: int = 0) -> list[int]:
    """Walk a rows x cols grid with wrap-around step (dr, dc), collecting valid cell indices < n."""
    rows = (n + cols - 1) // cols
    visited = set()
    out: list[int] = []
    # Sweep all orbits starting from (start_r, start_c)
    for off_r in range(rows):
        for off_c in range(cols):
            r = (start_r + off_r) % rows
            c = (start_c + off_c) % cols
            while (r, c) not in visited:
                visited.add((r, c))
                idx = r * cols + c
                if idx < n:
                    out.append(idx)
                r = (r + dr) % rows
                c = (c + dc) % cols
    return out


def spiral_perm(n: int, cols: int, cw: bool = True, inward: bool = True) -> list[int]:
    rows = (n + cols - 1) // cols
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    order: list[int] = []
    while top <= bottom and left <= right:
        if cw:
            for c in range(left, right + 1):
                order.append(top * cols + c)
            top += 1
            for r in range(top, bottom + 1):
                order.append(r * cols + right)
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    order.append(bottom * cols + c)
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    order.append(r * cols + left)
                left += 1
        else:
            for r in range(top, bottom + 1):
                order.append(r * cols + left)
            left += 1
            for c in range(left, right + 1):
                order.append(bottom * cols + c)
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    order.append(r * cols + right)
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    order.append(top * cols + c)
                top += 1
    valid = [i for i in order if i < n]
    return valid if inward else list(reversed(valid))


def run_exp5() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    routes: list[tuple[str, list[int]]] = []

    # 1) Circular mod-97 strides (since 97 is prime, EVERY step 1..96 visits all 97 chars!)
    # Includes compass 6-point, 11-deg, 24-hour, 32-point, 67/68-deg (ENE=67.5 deg), etc.
    for step in range(2, N):
        for start in (0, 1, 6, 21, 31, 63, 67, 68):
            p = [(start + step * i) % N for i in range(N)]
            routes.append((f"mod97_step{step}_st{start}", p))

    # 2) 2D grid geometric vectors (dr, dc) including knight moves & ENE angles (2,1), (3,1), (1,2), (5,2), etc.
    vectors = [
        (1, 1), (1, -1), (-1, 1), (-1, -1),
        (1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1),
        (1, 3), (3, 1), (-1, 3), (2, 3), (3, 2), (2, 5), (5, 2),
    ]
    for cols in (7, 8, 9, 10, 11, 12, 13, 14, 16, 24, 31):
        for dr, dc in vectors:
            p = grid_vector_perm(N, cols, dr, dc)
            routes.append((f"vec_w{cols}_d{dr}_{dc}", p))
            routes.append((f"vec_w{cols}_d{dr}_{dc}_inv", invert_perm(p)))
        # Spirals (CW/CCW, inward/outward)
        for cw in (True, False):
            for inw in (True, False):
                p = spiral_perm(N, cols, cw=cw, inward=inw)
                routes.append((f"spiral_w{cols}_{'cw' if cw else 'ccw'}_{'in' if inw else 'out'}", p))

    # Deduplicate routes
    seen = set()
    uniq_routes = []
    for name, p in routes:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq_routes.append((name, p))

    for name, perm in uniq_routes:
        res = eval_perm_periodic(perm, range(2, 13), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best["matches"], best["cv"], best["ioc"]):
            best = {**res, "route": name}

    return {
        "name": "Exp 5: Compass-Point & 2D-Vector Geometric Routes x Periodic Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_routes": len(uniq_routes),
        "total_evals": total_evals,
        "best": best,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp1, run_exp2, run_exp3, run_exp4, run_exp5):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 EXPERIMENTS COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
