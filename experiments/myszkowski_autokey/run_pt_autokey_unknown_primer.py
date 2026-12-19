#!/usr/bin/env python3
"""Exact Unknown-Primer PT-Autokey Solver under Tied-Column Myszkowski Transposition.

Complements the exact unknown-primer CT-autokey proof in run_myszkowski_autokey.py.
Removes the primer == keyword constraint completely: tests ALL 26^w arbitrary unknown
primers K in Z_26^w (primer length L = w) simultaneously via exact output->input chain
recurrences under BOTH composition orders (Sub->Trans and Trans->Sub), BOTH directions
(fwd and inv), BOTH alphabets (STD and KRYPTOS), and ALL 3 modes (Vig, Beau, Var) = 24
PT-autokey settings per tied Myszkowski weak order.

Sections:
  1. Independent small brute-force oracle (n=17, w=3, all 26^3 = 17,576 primers)
     verifying exact set-equality across all 12 (mode, order, dir) combinations and
     mixed-parity / partial-residue / inconsistent chain endpoints.
  2. Four planted 97-char real English passage controls (Conrad prose) with
     independently chosen primers (K != W) at w=7, w=9, w=10, scanned blindly across
     all 42,252 w=7 arbitrary tied weak orders or all dictionary tied weak orders.
  3. Real K4 exact scan:
     - Primary w=7: all 42,252 arbitrary tied weak orders x 24 PT-autokey settings
       (1,014,048 checks covering all 26^7 primers each).
     - Tied dictionary routes w=8..16: all 103,627 unique tied weak orders x 24
       PT-autokey settings (2,487,048 checks covering all 26^w primers each).
     - Any K4 survivors get strictly forced 73-char domain computation, independent
       English trigram scoring, and forward 97/97 re-encryption verification.

Strictly <= 2 compute threads. Writes pt_autokey_unknown_primer_results.json.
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
from experiments.myszkowski_autokey.run_myszkowski_autokey import (
    autokey_decrypt_scalar,
    autokey_encrypt_scalar,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "pt_autokey_unknown_primer_results.json"

N_K4 = 97
ALL_POS = np.array([pos for pos, _ in ALL_24_CRIBS], dtype=np.int32)
ALL_CHARS = [STD_ALPHABET[ch] if isinstance(ch, int) else ch for _, ch in ALL_24_CRIBS]
NON_CRIB_POS = [i for i in range(N_K4) if i not in set(ALL_POS.tolist())]


# ---------------------------------------------------------------------------
# 1. Scalar Reference with Independent Route + Independent Primer
# ---------------------------------------------------------------------------

def encrypt_pt_autokey_route(
    pt_str: str,
    wo: tuple[int, ...],
    primer_str: str,
    alpha: str,
    mode: str,
    order: str,
    direction: str,
) -> str:
    amap = {ch: i for i, ch in enumerate(alpha)}
    pt_idx = [amap[ch] for ch in pt_str]
    pr_idx = [amap[ch] for ch in primer_str]
    n = len(pt_str)
    perm = myszkowski_perm(wo, n)
    inv = [0] * n
    for j, orig in enumerate(perm):
        inv[orig] = j

    def apply_trans(arr: list[int]) -> list[int]:
        return [arr[i] for i in (perm if direction == "fwd" else inv)]

    if order == "Sub->Trans":
        mid = autokey_encrypt_scalar(pt_idx, pr_idx, "pt", mode)
        out = apply_trans(mid)
    else:
        mid = apply_trans(pt_idx)
        out = autokey_encrypt_scalar(mid, pr_idx, "pt", mode)
    return "".join(alpha[x] for x in out)


def decrypt_pt_autokey_route(
    ct_str: str,
    wo: tuple[int, ...],
    primer_idx: list[int],
    alpha: str,
    mode: str,
    order: str,
    direction: str,
) -> str:
    amap = {ch: i for i, ch in enumerate(alpha)}
    ct_idx = [amap[ch] for ch in ct_str]
    n = len(ct_str)
    perm = myszkowski_perm(wo, n)
    inv = [0] * n
    for j, orig in enumerate(perm):
        inv[orig] = j

    def invert_trans(arr: list[int]) -> list[int]:
        return [arr[i] for i in (inv if direction == "fwd" else perm)]

    if order == "Sub->Trans":
        mid = invert_trans(ct_idx)
        out = autokey_decrypt_scalar(mid, primer_idx, "pt", mode)
    else:
        mid = autokey_decrypt_scalar(ct_idx, primer_idx, "pt", mode)
        out = invert_trans(mid)
    return "".join(alpha[x] for x in out)


# ---------------------------------------------------------------------------
# 2. Exact Output->Input Chain Recurrence Solver (Scalar Reference + Forced Domain)
# ---------------------------------------------------------------------------

def solve_pt_autokey_chain_scalar(
    ct_idx: list[int],
    crib_pairs: list[tuple[int, int]],
    wo: tuple[int, ...],
    L: int,
    mode: str,
    order: str,
    direction: str,
) -> tuple[bool, list[int | None], list[int | None]]:
    """Exact output->input chain recurrence consistency check and forced domain solver.

    Returns:
        (is_consistent, forced_primer[0..L-1], forced_plaintext[0..n-1])
    where None indicates an unconstrained coordinate (residue class with 0 crib hits).
    """
    n = len(ct_idx)
    perm = myszkowski_perm(wo, n)
    inv = [0] * n
    for j, orig in enumerate(perm):
        inv[orig] = j

    # Identify autokey output Y[0..n-1] (always fully known) and known input pairs (j, X[j])
    if order == "Sub->Trans":
        # Y = T^-1(C), X = P
        Y = [ct_idx[i] for i in (inv if direction == "fwd" else perm)]
        known_X = list(crib_pairs)
    else:
        # Y = C, X = T(P)
        # fwd: M[j] = P[perm[j]] => P[p] is at j = inv[p]
        # inv: M[j] = P[inv[j]]  => P[p] is at j = perm[p]
        Y = list(ct_idx)
        pos_map = inv if direction == "fwd" else perm
        known_X = [(pos_map[p], val) for p, val in crib_pairs]

    # Precompute cumulative recurrence F[j] from Y[0..n-1]
    F = [0] * n
    for j in range(n):
        if j < L:
            F[j] = Y[j]
        else:
            if mode == "vig":
                F[j] = (Y[j] - F[j - L]) % 26
            else:  # beau or var
                F[j] = (Y[j] + F[j - L]) % 26

    # Check consistency of implied primer K[r] across all known endpoints in each residue r
    forced_k: list[int | None] = [None] * L
    for j, x_val in known_X:
        r = j % L
        t = j // L
        if mode == "vig":
            # X[r + tL] = (-1)^(t+1) * K[r] + F[r + tL] (mod 26)
            diff = (x_val - F[j]) % 26
            k_imp = (-diff) % 26 if (t % 2 == 0) else diff
        elif mode == "beau":
            # X[r + tL] = K[r] - F[r + tL] (mod 26)
            k_imp = (x_val + F[j]) % 26
        else:  # var
            # X[r + tL] = K[r] + F[r + tL] (mod 26)
            k_imp = (x_val - F[j]) % 26

        if forced_k[r] is None:
            forced_k[r] = k_imp
        elif forced_k[r] != k_imp:
            return False, forced_k, [None] * n

    # Reconstruct strictly forced input X[0..n-1], then invert trans if Trans->Sub
    forced_X: list[int | None] = [None] * n
    for j in range(n):
        r = j % L
        kr = forced_k[r]
        if kr is None:
            continue
        t = j // L
        if mode == "vig":
            term = (-kr) % 26 if (t % 2 == 0) else kr
            forced_X[j] = (term + F[j]) % 26
        elif mode == "beau":
            forced_X[j] = (kr - F[j]) % 26
        else:
            forced_X[j] = (kr + F[j]) % 26

    if order == "Sub->Trans":
        forced_P = forced_X
    else:
        # P = T^-1(X)
        forced_P = [forced_X[i] for i in (inv if direction == "fwd" else perm)]

    return True, forced_k, forced_P


# ---------------------------------------------------------------------------
# 3. Independent Small Brute-Force Oracle (w=3, all 26^3 = 17,576 primers)
# ---------------------------------------------------------------------------

def run_small_oracle_verification() -> dict[str, Any]:
    """Exhaustively enumerate all 26^3 = 17,576 primers on n=17, w=3 tied route (0,1,0)
    across all 12 (mode, order, dir) combinations and 3 endpoint regimes:
      A) Full-residue mixed-parity endpoints (unique primer)
      B) Partial-residue mixed endpoints (residue r=2 has 0 cribs -> exactly 26 primers)
      C) Corrupted ciphertext (0 primers)
    Verifies exact set-equality between brute-force oracle and chain-recurrence solver.
    """
    n = 17
    wo = (0, 1, 0)  # tied w=3 Myszkowski route
    L = 3
    alpha = STD_ALPHABET
    amap = {ch: i for i, ch in enumerate(alpha)}
    true_pt = "THEQUICKBROWNFOXJ"
    true_primer = "QZX"
    true_pt_idx = [amap[ch] for ch in true_pt]

    # Precompute all 17,576 primers as array
    all_primers = [[a, b, c] for a in range(26) for b in range(26) for c in range(26)]

    # Regimes:
    # A: positions 0, 1, 2, 3, 4, 8, 9, 13 (all 3 residues, mixed even/odd steps t=0,1,2,3,4)
    # B: positions 0, 1, 3, 4, 6, 10 (only residues 0 and 1 in Sub->Trans; in Trans->Sub may vary)
    #    We test exact set-equality regardless of which residues are hit!
    regimes = {
        "A_full_mixed_parity": [0, 1, 2, 3, 4, 8, 9, 13],
        "B_partial_residue_mixed": [0, 1, 3, 4, 6, 10],
        "C_corrupted_inconsistent": [0, 1, 2, 3, 4, 8, 9, 13],
    }

    total_cases = 0
    passed_cases = 0
    details = []

    for mode in ("vig", "beau", "var"):
        for order in ("Sub->Trans", "Trans->Sub"):
            for direction in ("fwd", "inv"):
                ct_str = encrypt_pt_autokey_route(true_pt, wo, true_primer, alpha, mode, order, direction)
                ct_idx_clean = [amap[ch] for ch in ct_str]
                ct_idx_bad = list(ct_idx_clean)
                ct_idx_bad[5] = (ct_idx_bad[5] + 7) % 26  # break consistency

                for rname, pos_list in regimes.items():
                    total_cases += 1
                    ct_use = ct_idx_bad if rname == "C_corrupted_inconsistent" else ct_idx_clean
                    cribs = [(p, true_pt_idx[p]) for p in pos_list]

                    # 1) Chain-recurrence solver
                    ok, forced_k, forced_p = solve_pt_autokey_chain_scalar(
                        ct_use, cribs, wo, L, mode, order, direction
                    )
                    if not ok:
                        solver_primers: set[tuple[int, int, int]] = set()
                    else:
                        ranges = [
                            [forced_k[r]] if forced_k[r] is not None else list(range(26))
                            for r in range(L)
                        ]
                        solver_primers = {
                            (a, b, c) for a in ranges[0] for b in ranges[1] for c in ranges[2]
                        }

                    # 2) Independent brute-force oracle over all 17,576 primers
                    perm = myszkowski_perm(wo, n)
                    inv = [0] * n
                    for j, orig in enumerate(perm):
                        inv[orig] = j
                    if order == "Sub->Trans":
                        mid_ct = [ct_use[i] for i in (inv if direction == "fwd" else perm)]
                    oracle_primers: set[tuple[int, int, int]] = set()
                    for pr in all_primers:
                        if order == "Sub->Trans":
                            pt_dec = autokey_decrypt_scalar(mid_ct, pr, "pt", mode)
                        else:
                            mid_dec = autokey_decrypt_scalar(ct_use, pr, "pt", mode)
                            pt_dec = [mid_dec[i] for i in (inv if direction == "fwd" else perm)]
                        if all(pt_dec[p] == v for p, v in cribs):
                            oracle_primers.add((pr[0], pr[1], pr[2]))

                    # 3) Verify exact set equality AND forced plaintext accuracy
                    set_match = solver_primers == oracle_primers
                    pt_match = True
                    if ok and rname != "C_corrupted_inconsistent":
                        for i, val in enumerate(forced_p):
                            if val is not None and val != true_pt_idx[i]:
                                pt_match = False
                                break

                    if set_match and pt_match:
                        passed_cases += 1
                    else:
                        details.append({
                            "mode": mode, "order": order, "dir": direction, "regime": rname,
                            "solver_count": len(solver_primers), "oracle_count": len(oracle_primers),
                            "pt_match": pt_match,
                        })

    return {
        "n": n,
        "w": L,
        "weak_order": list(wo),
        "primers_enumerated_per_case": 26 ** L,
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "all_passed": passed_cases == total_cases,
        "failures": details,
    }


# ---------------------------------------------------------------------------
# 4. Vectorized Batch Unknown-Primer PT-Autokey Scanner (All 24 Settings)
# ---------------------------------------------------------------------------

def scan_pt_autokey_unknown_primer_batch(
    ct_str: str,
    wo_by_width: dict[int, list[tuple[int, ...]]],
    crib_pos: np.ndarray = ALL_POS,
    crib_chars: list[str] = ALL_CHARS,
    tag: str = "",
) -> dict[str, Any]:
    """Exact unknown-primer PT-autokey constraint propagation across all 24 settings:
    {STD, KRYPTOS} x {vig, beau, var} x {Sub->Trans, Trans->Sub} x {fwd, inv}.
    Primer length L = w (equal to Myszkowski width). Zero primer enumeration; covers all 26^w primers.
    """
    t0 = time.perf_counter()
    n = len(ct_str)
    max_crib_pos = int(np.max(crib_pos))
    n_cribs = len(crib_pos)
    alphas = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

    ct_by_a: dict[str, np.ndarray] = {}
    crib_val_by_a: dict[str, np.ndarray] = {}
    for aname, astr in alphas.items():
        amap = {ch: i for i, ch in enumerate(astr)}
        ct_by_a[aname] = np.array([amap[ch] for ch in ct_str], dtype=np.int16)
        crib_val_by_a[aname] = np.array([amap[ch] for ch in crib_chars], dtype=np.int16)

    survivors: list[dict[str, Any]] = []
    total_checks = 0
    total_wo = 0
    CHUNK = 4096

    for w, wlist in sorted(wo_by_width.items()):
        total_wo += len(wlist)

        # Precompute fixed-position residue pairs for Sub->Trans
        res_groups: dict[int, list[int]] = defaultdict(list)
        for ci, p in enumerate(crib_pos.tolist()):
            res_groups[p % w].append(ci)
        subtrans_pairs: list[tuple[int, int]] = []
        for idxs in res_groups.values():
            for a, b in zip(idxs, idxs[1:]):
                subtrans_pairs.append((a, b))
        # Precompute vig sign (-1)^(t+1) at fixed crib positions for Sub->Trans
        t_sub = crib_pos // w
        vig_sign_sub = np.where((t_sub % 2) == 0, -1, 1).astype(np.int16)

        # Precompute F_trans (for Trans->Sub where Y = C is FIXED!)
        # For each (aname, mode), F_ct[0..n-1] and vig_sign_all[0..n-1]
        t_all = np.arange(n, dtype=np.int16) // w
        vig_sign_all = np.where((t_all % 2) == 0, -1, 1).astype(np.int16)
        res_all = (np.arange(n, dtype=np.int16) % w)

        F_ct_cache: dict[tuple[str, str], np.ndarray] = {}
        for aname in ("STD", "KRYPTOS"):
            Y_ct = ct_by_a[aname]
            F_add = Y_ct.copy()
            F_alt = Y_ct.copy()
            for j in range(w, n):
                F_add[j] = (F_add[j] + F_add[j - w]) % 26
                F_alt[j] = (F_alt[j] - F_alt[j - w]) % 26
            F_ct_cache[(aname, "vig")] = F_alt
            F_ct_cache[(aname, "beau")] = F_add
            F_ct_cache[(aname, "var")] = F_add

        for start in range(0, len(wlist), CHUNK):
            batch_wo = wlist[start : start + CHUNK]
            B = len(batch_wo)
            perm_b = np.empty((B, n), dtype=np.int32)
            inv_b = np.empty((B, n), dtype=np.int32)
            for bi, wo in enumerate(batch_wo):
                p = myszkowski_perm(wo, n)
                perm_b[bi] = p
                inv_b[bi, p] = np.arange(n, dtype=np.int32)
            rows = np.arange(B, dtype=np.int32)

            for direction in ("fwd", "inv"):
                # 1) Sub->Trans: Y = T^-1(C), only need indices 0..max_crib_pos
                idx_sub = inv_b[:, : max_crib_pos + 1] if direction == "fwd" else perm_b[:, : max_crib_pos + 1]
                # 2) Trans->Sub: crib positions in M are J = inv[crib_pos] (fwd) or perm[crib_pos] (inv)
                J_ts = inv_b[:, crib_pos] if direction == "fwd" else perm_b[:, crib_pos]
                R_ts = res_all[J_ts]  # (B, n_cribs)
                S_ts = vig_sign_all[J_ts]  # (B, n_cribs)

                for aname in ("STD", "KRYPTOS"):
                    ct_arr = ct_by_a[aname]
                    x_crib = crib_val_by_a[aname]  # (n_cribs,)

                    # --- Sub->Trans ---
                    Y_sub = ct_arr[idx_sub]  # (B, max_crib_pos+1)
                    F_add = Y_sub.copy()
                    F_alt = Y_sub.copy()
                    lim = max_crib_pos + 1
                    for s0 in range(w, lim, w):
                        e0 = min(s0 + w, lim)
                        F_add[:, s0:e0] = (F_add[:, s0:e0] + F_add[:, s0 - w : e0 - w]) % 26
                        F_alt[:, s0:e0] = (F_alt[:, s0:e0] - F_alt[:, s0 - w : e0 - w]) % 26

                    F_add_c = F_add[:, crib_pos]  # (B, n_cribs)
                    F_alt_c = F_alt[:, crib_pos]  # (B, n_cribs)

                    for mode in ("vig", "beau", "var"):
                        total_checks += B
                        if mode == "vig":
                            K_imp = ((x_crib[None, :] - F_alt_c) * vig_sign_sub[None, :]) % 26
                        elif mode == "beau":
                            K_imp = (x_crib[None, :] + F_add_c) % 26
                        else:
                            K_imp = (x_crib[None, :] - F_add_c) % 26

                        ok = np.ones(B, dtype=bool)
                        for a_ci, b_ci in subtrans_pairs:
                            ok &= (K_imp[:, a_ci] == K_imp[:, b_ci])
                            if not np.any(ok):
                                break
                        if np.any(ok):
                            for bi in np.flatnonzero(ok):
                                wo_hit = batch_wo[int(bi)]
                                # Double check with scalar reference & extract forced domain
                                ok_sc, fk, fp = solve_pt_autokey_chain_scalar(
                                    ct_arr.tolist(),
                                    list(zip(crib_pos.tolist(), x_crib.tolist())),
                                    wo_hit, w, mode, "Sub->Trans", direction,
                                )
                                assert ok_sc, "Batch vs scalar mismatch in Sub->Trans!"
                                survivors.append({
                                    "width": w,
                                    "weak_order": list(wo_hit),
                                    "alphabet": aname,
                                    "mode": mode,
                                    "order": "Sub->Trans",
                                    "dir": direction,
                                    "forced_primer": fk,
                                    "n_forced_primer_chars": sum(v is not None for v in fk),
                                    "n_forced_noncrib_73": sum(fp[i] is not None for i in NON_CRIB_POS),
                                    "forced_plaintext_idx": fp,
                                })

                    # --- Trans->Sub ---
                    for mode in ("vig", "beau", "var"):
                        total_checks += B
                        F_j = F_ct_cache[(aname, mode)][J_ts]  # (B, n_cribs)
                        if mode == "vig":
                            K_imp = ((x_crib[None, :] - F_j) * S_ts) % 26
                        elif mode == "beau":
                            K_imp = (x_crib[None, :] + F_j) % 26
                        else:
                            K_imp = (x_crib[None, :] - F_j) % 26

                        first_k = np.full((B, w), -1, dtype=np.int16)
                        ok = np.ones(B, dtype=bool)
                        for ci in range(n_cribs):
                            rc = R_ts[:, ci]
                            kc = K_imp[:, ci]
                            cur = first_k[rows, rc]
                            ok &= (cur == -1) | (cur == kc)
                            if not np.any(ok):
                                break
                            first_k[rows, rc] = np.where(cur == -1, kc, cur)

                        if np.any(ok):
                            for bi in np.flatnonzero(ok):
                                wo_hit = batch_wo[int(bi)]
                                ok_sc, fk, fp = solve_pt_autokey_chain_scalar(
                                    ct_arr.tolist(),
                                    list(zip(crib_pos.tolist(), x_crib.tolist())),
                                    wo_hit, w, mode, "Trans->Sub", direction,
                                )
                                assert ok_sc, "Batch vs scalar mismatch in Trans->Sub!"
                                survivors.append({
                                    "width": w,
                                    "weak_order": list(wo_hit),
                                    "alphabet": aname,
                                    "mode": mode,
                                    "order": "Trans->Sub",
                                    "dir": direction,
                                    "forced_primer": fk,
                                    "n_forced_primer_chars": sum(v is not None for v in fk),
                                    "n_forced_noncrib_73": sum(fp[i] is not None for i in NON_CRIB_POS),
                                    "forced_plaintext_idx": fp,
                                })

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "tag": tag,
        "n_tied_weak_orders": total_wo,
        "total_map_x_setting_checks_covering_all_26_pow_w_primers": total_checks,
        "exact_24crib_survivors_count": len(survivors),
        "survivors": survivors,
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# 5. Load Tied Dictionary Weak Orders (w=8..16, excluding no-tie & all-equal)
# ---------------------------------------------------------------------------

def load_dict_tied_weak_orders_8_16() -> dict[int, list[tuple[int, ...]]]:
    seen_wo: dict[int, set[tuple[int, ...]]] = defaultdict(set)
    candidates: set[str] = set()
    for w in SCULPTURE_WORDS:
        u = "".join(ch for ch in w.upper() if "A" <= ch <= "Z")
        if 8 <= len(u) <= 16:
            candidates.add(u)
    with open(DICT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            u = line.strip().upper()
            if 8 <= len(u) <= 16 and u.isalpha():
                candidates.add(u)
    for u in candidates:
        n_uniq = len(set(u))
        if n_uniq < len(u) and n_uniq >= 2:
            seen_wo[len(u)].add(keyword_to_weak_order(u))
    return {w: sorted(s) for w, s in sorted(seen_wo.items())}


# ---------------------------------------------------------------------------
# 6. Planted 97-Char Real English Passage Controls (Independent Primers K != W)
# ---------------------------------------------------------------------------

def make_planted_passage(body_a: str, body_b: str, body_c: str) -> str:
    """Build a 97-char natural English passage with EASTNORTHEAST at 21..33 and BERLINCLOCK at 63..73."""
    a = "".join(ch for ch in body_a.upper() if "A" <= ch <= "Z")[:21]
    b = "".join(ch for ch in body_b.upper() if "A" <= ch <= "Z")[:29]
    c = "".join(ch for ch in body_c.upper() if "A" <= ch <= "Z")[:23]
    pt = a + ENE_WORD + b + BC_WORD + c
    assert len(pt) == 97
    assert pt[ENE_START : ENE_START + 13] == ENE_WORD
    assert pt[BC_START : BC_START + 11] == BC_WORD
    return pt


def run_planted_controls(
    wo_w7: list[tuple[int, ...]],
    wo_dict: dict[int, list[tuple[int, ...]]],
    trigram_model: Any,
) -> list[dict[str, Any]]:
    """Plant 4 real 97-char English passages with independently chosen primers (K != W),
    run blind unknown-primer recovery over the full width pool, verify forced 73-char
    domains and 97/97 forward re-encryption.
    """
    passages = [
        make_planted_passage(
            "THELIGHTSOFTHEHARBORWEREFADING",
            "ACROSSTHEDARKWATEROFTHECHANNELANDTHESHIPSMOVED",
            "SLOWLYINTOTHEQUIETNIGHTAIR",
        ),
        make_planted_passage(
            "UNDERTHESTONESTAIRSOFTHETOWER",
            "ASECRETPASSAGELEDTOWARDSTHEOLDLIBRARYCHAMBERS",
            "WHEREANCIENTMAPSKEPTWATCH",
        ),
        make_planted_passage(
            "WHENAUTUMNWINDSBLOWOVERBERLIN",
            "SHADOWSCREEPALONGTHECOURTYARDWALLSUNTILTHEBELL",
            "STRIKESMIDNIGHTINTHEFOGGY",
        ),
        make_planted_passage(
            "BEHINDTHECOPPERSCREENINTHEYARD",
            "CARVEDLETTERSHOLDTHEMEMORYOFADISTANTEXPEDITION",
            "ACROSSDESERTSANDSILENTSEA",
        ),
    ]

    specs = [
        ("ctrl1_w7_vig_KRY_SubTrans_fwd", passages[0], "BANANAS", "QWERTYU", "KRYPTOS", "vig", "Sub->Trans", "fwd"),
        ("ctrl2_w7_beau_STD_TransSub_inv", passages[1], "PALETTE", "ZXCVBNM", "STD", "beau", "Trans->Sub", "inv"),
        ("ctrl3_w10_var_KRY_TransSub_fwd", passages[2], "PALIMPSEST", "LIGHTHOUSE", "KRYPTOS", "var", "Trans->Sub", "fwd"),
        ("ctrl4_w9_vig_STD_SubTrans_inv", passages[3], "APPARATUS", "SUBMARINE", "STD", "vig", "Sub->Trans", "inv"),
    ]

    results = []
    for name, pt, route_kw, indep_primer, alpha_name, mode, order, direction in specs:
        alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
        amap = {ch: i for i, ch in enumerate(alpha)}
        w = len(route_kw)
        assert len(indep_primer) == w and indep_primer != route_kw
        true_wo = keyword_to_weak_order(route_kw)
        ct = encrypt_pt_autokey_route(pt, true_wo, indep_primer, alpha, mode, order, direction)

        pool = {w: wo_w7 if w == 7 else wo_dict[w]}
        scan = scan_pt_autokey_unknown_primer_batch(ct, pool, tag=name)

        # Verify true route+setting is among survivors, and check forced primer + 73-char domain + forward re-enc
        matched = None
        for s in scan["survivors"]:
            if (
                tuple(s["weak_order"]) == true_wo
                and s["alphabet"] == alpha_name
                and s["mode"] == mode
                and s["order"] == order
                and s["dir"] == direction
            ):
                matched = s
                break
        assert matched is not None, f"Control {name} failed to recover true route!"

        # Check forced primer matches true independent primer on all forced positions
        true_pr_idx = [amap[ch] for ch in indep_primer]
        fk = matched["forced_primer"]
        primer_exact = all(fk[r] == true_pr_idx[r] for r in range(w) if fk[r] is not None)
        assert primer_exact, f"Control {name} forced primer mismatch!"

        # Check forced 73 non-crib characters match true plaintext
        fp = matched["forced_plaintext_idx"]
        forced_pt_chars = [alpha[v] if v is not None else "?" for v in fp]
        forced_73_exact = all(
            forced_pt_chars[i] == pt[i] for i in NON_CRIB_POS if fp[i] is not None
        )
        assert forced_73_exact, f"Control {name} forced 73-char mismatch!"

        # If all w primer chars forced, verify full 97/97 forward re-encryption
        reenc_97_ok = False
        recovered_primer_str = "".join(alpha[v] if v is not None else "?" for v in fk)
        if matched["n_forced_primer_chars"] == w:
            rec_pt = "".join(forced_pt_chars)
            reenc_ct = encrypt_pt_autokey_route(rec_pt, true_wo, recovered_primer_str, alpha, mode, order, direction)
            reenc_97_ok = (reenc_ct == ct and rec_pt == pt)
            assert reenc_97_ok, f"Control {name} 97/97 forward re-encryption failed!"

        results.append({
            "name": name,
            "width": w,
            "route_keyword": route_kw,
            "true_weak_order": list(true_wo),
            "independent_primer": indep_primer,
            "recovered_primer": recovered_primer_str,
            "setting": f"{alpha_name}/{mode}/{order}/{direction}",
            "total_survivors_in_width_pool": scan["exact_24crib_survivors_count"],
            "n_forced_primer_chars": matched["n_forced_primer_chars"],
            "n_forced_noncrib_73": matched["n_forced_noncrib_73"],
            "primer_exact_on_forced": primer_exact,
            "forced_73_exact": forced_73_exact,
            "reenc_97_exact": reenc_97_ok,
        })
    return results


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    print("=== Exact Unknown-Primer PT-Autokey under Tied Myszkowski Routes ===", flush=True)

    # 1. Small brute-force oracle verification
    print("[1/4] Running independent small brute-force oracle (n=17, w=3, 26^3=17,576 primers x 36 cases)...", flush=True)
    oracle_res = run_small_oracle_verification()
    print(f"      Oracle: {oracle_res['passed_cases']}/{oracle_res['total_cases']} exact set-equality matches.", flush=True)
    assert oracle_res["all_passed"], f"Oracle failed: {oracle_res['failures']}"

    # 2. Load tied weak orders (w=7 all 42,252; w=8..16 all 103,627 dict)
    print("[2/4] Loading w=7 (all 42,252 arbitrary tied) and w=8..16 (all dict tied) weak orders...", flush=True)
    wo_w7 = enumerate_tied_weak_orders(7)
    wo_dict_8_16 = load_dict_tied_weak_orders_8_16()
    n_dict_8_16 = sum(len(v) for v in wo_dict_8_16.values())
    print(f"      Loaded w=7: {len(wo_w7):,}; w=8..16 dict: {n_dict_8_16:,}", flush=True)

    # 3. Planted 97-char real English passage controls with independent primers
    print("[3/4] Running 4 planted 97-char real English passage controls (K != W)...", flush=True)
    trigram = train_local_trigram()
    ctrl_res = run_planted_controls(wo_w7, wo_dict_8_16, trigram)
    for c in ctrl_res:
        print(
            f"      {c['name']}: survivors={c['total_survivors_in_width_pool']}, "
            f"primer={c['recovered_primer']}/{c['independent_primer']}, "
            f"forced73={c['n_forced_noncrib_73']}/73, reenc97={c['reenc_97_exact']}",
            flush=True,
        )

    # 4. Real K4 scans: w=7 arbitrary and w=8..16 dictionary
    print("[4/4] Running real K4 unknown-primer PT-autokey scans (all 24 settings, all 26^w primers)...", flush=True)
    k4_w7 = scan_pt_autokey_unknown_primer_batch(K4_CT, {7: wo_w7}, tag="k4_pt_autokey_w7_all_42252")
    print(
        f"      K4 w=7: {k4_w7['total_map_x_setting_checks_covering_all_26_pow_w_primers']:,} checks -> "
        f"{k4_w7['exact_24crib_survivors_count']} survivors ({k4_w7['elapsed_seconds']}s)",
        flush=True,
    )

    k4_w8_16 = scan_pt_autokey_unknown_primer_batch(K4_CT, wo_dict_8_16, tag="k4_pt_autokey_w8_16_dict")
    print(
        f"      K4 w=8..16: {k4_w8_16['total_map_x_setting_checks_covering_all_26_pow_w_primers']:,} checks -> "
        f"{k4_w8_16['exact_24crib_survivors_count']} survivors ({k4_w8_16['elapsed_seconds']}s)",
        flush=True,
    )

    # Score any K4 survivors on independent forced non-crib predictions & verify forward
    all_k4_survivors = k4_w7["survivors"] + k4_w8_16["survivors"]
    scored_survivors = []
    for s in all_k4_survivors:
        alpha = STD_ALPHABET if s["alphabet"] == "STD" else KRYPTOS_ALPHABET
        fp = s["forced_plaintext_idx"]
        noncrib_forced_str = "".join(alpha[fp[i]] for i in NON_CRIB_POS if fp[i] is not None)
        full_str = "".join(alpha[v] if v is not None else "?" for v in fp)
        tri_score = trigram.score_per_char(noncrib_forced_str) if len(noncrib_forced_str) >= 3 else -99.0
        reenc_ok = False
        if s["n_forced_primer_chars"] == s["width"]:
            pr_str = "".join(alpha[v] for v in s["forced_primer"])
            reenc = encrypt_pt_autokey_route(
                full_str, tuple(s["weak_order"]), pr_str, alpha, s["mode"], s["order"], s["dir"]
            )
            reenc_ok = (reenc == K4_CT)
        scored_survivors.append({
            "width": s["width"],
            "weak_order": s["weak_order"],
            "alphabet": s["alphabet"],
            "mode": s["mode"],
            "order": s["order"],
            "dir": s["dir"],
            "n_forced_primer_chars": s["n_forced_primer_chars"],
            "n_forced_noncrib_73": s["n_forced_noncrib_73"],
            "forced_noncrib_trigram_per_char": round(tri_score, 4),
            "reenc_97_ok": reenc_ok,
            "forced_plaintext_preview": full_str,
        })
    scored_survivors.sort(key=lambda x: x["forced_noncrib_trigram_per_char"], reverse=True)

    # Strip huge arrays from JSON summary
    k4_w7_out = {k: v for k, v in k4_w7.items() if k != "survivors"}
    k4_w8_16_out = {k: v for k, v in k4_w8_16.items() if k != "survivors"}

    total_elapsed = round(time.perf_counter() - t_start, 2)
    out = {
        "oracle_verification": oracle_res,
        "planted_97char_controls": ctrl_res,
        "k4_pt_autokey_unknown_primer_w7": k4_w7_out,
        "k4_pt_autokey_unknown_primer_w8_16": k4_w8_16_out,
        "k4_scored_survivors": scored_survivors[:25],
        "comparison_with_previous_ct_autokey": {
            "ct_autokey_w7_checks": 1014048,
            "ct_autokey_w7_survivors": 0,
            "ct_autokey_w8_16_checks": 2487048,
            "ct_autokey_w8_16_survivors": 0,
            "pt_autokey_w7_checks": k4_w7_out["total_map_x_setting_checks_covering_all_26_pow_w_primers"],
            "pt_autokey_w7_survivors": k4_w7_out["exact_24crib_survivors_count"],
            "pt_autokey_w8_16_checks": k4_w8_16_out["total_map_x_setting_checks_covering_all_26_pow_w_primers"],
            "pt_autokey_w8_16_survivors": k4_w8_16_out["exact_24crib_survivors_count"],
        },
        "total_elapsed_seconds": total_elapsed,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(f"Done in {total_elapsed}s. Wrote {OUT_JSON.name} (sha256={sha}).", flush=True)


if __name__ == "__main__":
    main()
