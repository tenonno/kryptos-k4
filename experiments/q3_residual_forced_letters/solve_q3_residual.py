#!/usr/bin/env python3
"""Independent OR-Tools CP-SAT Solver & Forced-Letter Prover for the 47 Residual Q3 Settings.

Completely independent from the prior Rust GF(2)/GF(13)/CRT solver:
  - Directly models the 26-letter alphabet ranking x[0..M-1] in {0..M-1} with AllDifferent(x),
    explicit primer rank variables primer_rank[0..L-1] in {0..M-1} (keeping primer freedom
    explicit for both fwd and rev directions), and exact mod-M linear congruences.
  - Independent forward encryption/decryption verifier shares zero code with the CP-SAT
    equation builder.
  - Pre-K4 verification suite:
      1. Small-alphabet (M=6) exhaustive brute-force agreement (SAT, UNSAT, exact forced set,
         cribs inside primer, and multi-solution cases).
      2. Blind 97-char synthetic positives (M=26): (a) cribs inside primer window,
         (b) two distinct alphabets matching the same 24 cribs; verifies 0 true unknown
         letters are ever falsely excluded.
      3. Known UNSAT real-K4 setting from prior audit.
  - Solves all 47 residual settings from q3_undetermined_ids.tsv in priority order
    (num_eqs desc, tie-break TSV order: 19[4], 18[2], then remaining 41), saving
    incrementally after every setting.
  - For every SAT setting, verifies 24/24 cribs + 97/97 independent re-encryption, and
    proves for each of the 73 unknown positions whether an alternative plaintext letter
    exists (recording FORCED / NON_FORCED with 2 distinct verified readings / UNKNOWN '?').
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
TSV_47_PATH = ROOT / "experiments" / "undetermined_audit_20261207" / "q3_undetermined_ids.tsv"
TRANS_BANK_PATH = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"
CHECKPOINT_JSONL = OUT_DIR / "results_47.jsonl"
SUMMARY_JSON = OUT_DIR / "q3_residual_results.json"

N_K4 = 97
CRIB_POS_SET = set(CRIB_CHARS.keys())
UNKNOWN_POS_0BASED = [i for i in range(N_K4) if i not in CRIB_POS_SET]


# ===========================================================================
# 1. INDEPENDENT Forward Encryption / Decryption Verifier (Zero CP-SAT Code)
# ===========================================================================

def indep_encrypt_trans_sub_ct_autokey(
    pt_str: str,
    alphabet_str: str,
    primer_str: str,
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
) -> str:
    """Independent forward encryption for Trans->Sub Quagmire III CT-Autokey.

    Convention (matching transpositions_bank.tsv & audit_rs):
      - Intermediate M[j] = P[perm[j]] for j in 0..n-1.
      - Indicator is alphabet_str[0] (rank 0).
      - fwd: j < lag uses primer_str[j]; j >= lag uses C[j - lag].
      - rev: j >= n - lag uses primer_str[j - (n - lag)]; j < n - lag uses C[j + lag].
      - Vig:     rank(C[j]) = (rank(M[j]) + rank(K[j])) % M
      - Beau:    rank(C[j]) = (rank(K[j]) - rank(M[j])) % M
      - VarBeau: rank(C[j]) = (rank(M[j]) - rank(K[j])) % M
    """
    n = len(pt_str)
    m_size = len(alphabet_str)
    assert len(perm) == n and len(primer_str) == lag
    rank = {ch: i for i, ch in enumerate(alphabet_str)}

    mid = [pt_str[perm[j]] for j in range(n)]
    ct = [""] * n

    if direction == "fwd":
        for j in range(n):
            k_ch = primer_str[j] if j < lag else ct[j - lag]
            rm = rank[mid[j]]
            rk = rank[k_ch]
            if mode == "Vig":
                rc = (rm + rk) % m_size
            elif mode == "Beau":
                rc = (rk - rm) % m_size
            elif mode == "VarBeau":
                rc = (rm - rk) % m_size
            else:
                raise ValueError(mode)
            ct[j] = alphabet_str[rc]
    elif direction == "rev":
        for j in range(n - 1, -1, -1):
            k_ch = primer_str[j - (n - lag)] if j >= n - lag else ct[j + lag]
            rm = rank[mid[j]]
            rk = rank[k_ch]
            if mode == "Vig":
                rc = (rm + rk) % m_size
            elif mode == "Beau":
                rc = (rk - rm) % m_size
            elif mode == "VarBeau":
                rc = (rm - rk) % m_size
            else:
                raise ValueError(mode)
            ct[j] = alphabet_str[rc]
    else:
        raise ValueError(direction)
    return "".join(ct)


def indep_decrypt_trans_sub_ct_autokey(
    ct_str: str,
    alphabet_str: str,
    primer_str: str,
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
) -> str:
    """Independent decryption for Trans->Sub Quagmire III CT-Autokey."""
    n = len(ct_str)
    m_size = len(alphabet_str)
    assert len(perm) == n and len(primer_str) == lag
    rank = {ch: i for i, ch in enumerate(alphabet_str)}

    pt = [""] * n
    for j in range(n):
        if direction == "fwd":
            k_ch = primer_str[j] if j < lag else ct_str[j - lag]
        else:
            k_ch = primer_str[j - (n - lag)] if j >= n - lag else ct_str[j + lag]
        rc = rank[ct_str[j]]
        rk = rank[k_ch]
        if mode == "Vig":
            rm = (rc - rk) % m_size
        elif mode == "Beau":
            rm = (rk - rc) % m_size
        elif mode == "VarBeau":
            rm = (rc + rk) % m_size
        else:
            raise ValueError(mode)
        pt[perm[j]] = alphabet_str[rm]
    return "".join(pt)


def verify_witness_independent(
    ct_str: str,
    cribs: dict[int, str],
    alphabet_str: str,
    primer_str: str,
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
) -> tuple[bool, str]:
    """Independently decrypt, verify all cribs, and re-encrypt all n characters."""
    pt_str = indep_decrypt_trans_sub_ct_autokey(ct_str, alphabet_str, primer_str, perm, direction, lag, mode)
    crib_ok = all(pt_str[p] == ch for p, ch in cribs.items())
    reenc = indep_encrypt_trans_sub_ct_autokey(pt_str, alphabet_str, primer_str, perm, direction, lag, mode)
    reenc_ok = (reenc == ct_str)
    return (crib_ok and reenc_ok), pt_str


# ===========================================================================
# 2. CP-SAT Constraint Builder & Solver (Separate from Verifier)
# ===========================================================================

def build_cpsat_model(
    ct_idx: list[int],
    cribs_idx: dict[int, int],
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
    m_size: int = 26,
    forbid_at_pos: tuple[int, int] | None = None,
) -> tuple[cp_model.CpModel, list[cp_model.IntVar], list[cp_model.IntVar]]:
    """Build exact CP-SAT model for Trans->Sub Quagmire III CT-Autokey.

    Variables:
      - x[0..m_size-1] in 0..m_size-1, AllDifferent(x)
      - primer_rank[0..lag-1] in 0..m_size-1
      - If m_size is even, also decompose x[a] = 2*h[a] + p[a] to give CP-SAT
        direct Boolean parity propagation (100% mathematically equivalent).
    If forbid_at_pos = (pos, ch_idx) is given, adds exact constraint that the
    decrypted letter at plaintext position `pos` is != `ch_idx`.
    """
    n = len(ct_idx)
    inv_perm = [0] * n
    for j, p in enumerate(perm):
        inv_perm[p] = j

    model = cp_model.CpModel()
    x = [model.NewIntVar(0, m_size - 1, f"x_{a}") for a in range(m_size)]
    model.AddAllDifferent(x)

    primer_rank = [model.NewIntVar(0, m_size - 1, f"pr_{t}") for t in range(lag)]

    # Optional exact parity decomposition when m_size is even (helps CP-SAT propagation)
    p_bit: list[cp_model.IntVar] | None = None
    pr_bit: list[cp_model.IntVar] | None = None
    if m_size % 2 == 0:
        half = m_size // 2
        p_bit = [model.NewBoolVar(f"pb_{a}") for a in range(m_size)]
        for a in range(m_size):
            h_a = model.NewIntVar(0, half - 1, f"h_{a}")
            model.Add(x[a] == 2 * h_a + p_bit[a])
        model.Add(sum(p_bit) == half)
        pr_bit = [model.NewBoolVar(f"prb_{t}") for t in range(lag)]
        for t in range(lag):
            hp_t = model.NewIntVar(0, half - 1, f"hpr_{t}")
            model.Add(primer_rank[t] == 2 * hp_t + pr_bit[t])

    def add_eq_mod_m(y_var: cp_model.IntVar, m_var: cp_model.IntVar, k_var: cp_model.IntVar,
                     yb: cp_model.IntVar | None, mb: cp_model.IntVar | None, kb: cp_model.IntVar | None,
                     tag: str) -> None:
        if mode == "Vig":
            # y - m - k == m_size * q, q in {-2, -1, 0}
            q = model.NewIntVar(-2, 1, f"q_{tag}")
            model.Add(y_var - m_var - k_var == m_size * q)
        elif mode == "Beau":
            # y + m - k == m_size * q, q in {-1, 0, 1}
            q = model.NewIntVar(-1, 2, f"q_{tag}")
            model.Add(y_var + m_var - k_var == m_size * q)
        elif mode == "VarBeau":
            # y - m + k == m_size * q, q in {-1, 0, 1}
            q = model.NewIntVar(-1, 2, f"q_{tag}")
            model.Add(y_var - m_var + k_var == m_size * q)
        else:
            raise ValueError(mode)
        if yb is not None and mb is not None and kb is not None:
            qp = model.NewIntVar(0, 1, f"qp_{tag}")
            model.Add(yb + mb + kb == 2 * qp)

    def get_key_var(j: int) -> tuple[cp_model.IntVar, cp_model.IntVar | None]:
        if direction == "fwd":
            if j < lag:
                return primer_rank[j], (pr_bit[j] if pr_bit is not None else None)
            kv = ct_idx[j - lag]
            return x[kv], (p_bit[kv] if p_bit is not None else None)
        else:
            if j >= n - lag:
                t = j - (n - lag)
                return primer_rank[t], (pr_bit[t] if pr_bit is not None else None)
            kv = ct_idx[j + lag]
            return x[kv], (p_bit[kv] if p_bit is not None else None)

    # Add all crib equations (both non-primer and primer!)
    for p_pos, p_val in sorted(cribs_idx.items()):
        j = inv_perm[p_pos]
        y_val = ct_idx[j]
        k_var, k_bit = get_key_var(j)
        add_eq_mod_m(
            x[y_val], x[p_val], k_var,
            p_bit[y_val] if p_bit is not None else None,
            p_bit[p_val] if p_bit is not None else None,
            k_bit,
            f"crib_{p_pos}",
        )

    # Optional inequality constraint: decrypted plaintext at `pos` != `ch_idx`
    if forbid_at_pos is not None:
        pos_f, ch_f = forbid_at_pos
        j_f = inv_perm[pos_f]
        y_f = ct_idx[j_f]
        k_var, _ = get_key_var(j_f)
        diff = model.NewIntVar(1, m_size - 1, "forbid_diff")
        q_f = model.NewIntVar(-2, 2, "forbid_q")
        if mode == "Vig":
            # (x[y] - k - x[ch_f]) mod M != 0
            model.Add(x[y_f] - k_var - x[ch_f] + m_size * q_f == diff)
        elif mode == "Beau":
            # (k - x[y] - x[ch_f]) mod M != 0
            model.Add(k_var - x[y_f] - x[ch_f] + m_size * q_f == diff)
        elif mode == "VarBeau":
            # (x[y] + k - x[ch_f]) mod M != 0
            model.Add(x[y_f] + k_var - x[ch_f] + m_size * q_f == diff)

    return model, x, primer_rank


def solve_cpsat_instance(
    ct_idx: list[int],
    cribs_idx: dict[int, int],
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
    m_size: int = 26,
    time_limit_s: float = 15.0,
    num_workers: int = 2,
    forbid_at_pos: tuple[int, int] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, x, primer_rank = build_cpsat_model(
        ct_idx, cribs_idx, perm, direction, lag, mode, m_size=m_size, forbid_at_pos=forbid_at_pos
    )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = num_workers
    solver.parameters.random_seed = 42
    status = solver.Solve(model)
    elapsed = round(time.perf_counter() - t0, 4)

    st_name = solver.StatusName(status)
    out: dict[str, Any] = {
        "status": "SAT" if status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
                  else ("UNSAT" if status == cp_model.INFEASIBLE else "UNKNOWN"),
        "raw_status": st_name,
        "elapsed_s": elapsed,
        "branches": solver.NumBranches(),
        "conflicts": solver.NumConflicts(),
    }
    if out["status"] == "SAT":
        ranks = [solver.Value(v) for v in x]
        # Convert ranks (letter -> rank) to alphabet string (rank -> letter)
        inv_alpha = [0] * m_size
        for ch_i, r in enumerate(ranks):
            inv_alpha[r] = ch_i
        pr_ranks = [solver.Value(v) for v in primer_rank]
        pr_letters = [inv_alpha[r] for r in pr_ranks]
        out["alphabet_idx"] = inv_alpha
        out["primer_idx"] = pr_letters
    return out


# ===========================================================================
# 3. Forced Unknown Letters Prover (with Opportunistic Witness Caching)
# ===========================================================================

def prove_forced_unknown_letters(
    ct_str: str,
    cribs: dict[int, str],
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
    alpha_chars: str,
    witness0_alpha: str,
    witness0_primer: str,
    per_pos_time_s: float = 10.0,
    num_workers: int = 2,
) -> dict[str, Any]:
    """For each unknown position, prove whether any alternative plaintext letter exists."""
    n = len(ct_str)
    m_size = len(alpha_chars)
    c2i = {ch: i for i, ch in enumerate(alpha_chars)}
    ct_idx = [c2i[ch] for ch in ct_str]
    cribs_idx = {p: c2i[ch] for p, ch in cribs.items()}
    inv_perm = [0] * n
    for j, p in enumerate(perm):
        inv_perm[p] = j

    ok0, pt0 = verify_witness_independent(ct_str, cribs, witness0_alpha, witness0_primer, perm, direction, lag, mode)
    assert ok0, "Witness 0 failed independent 97/97 re-encryption!"

    # Track status per unknown position (0-based)
    unknown_positions = [i for i in range(n) if i not in cribs]
    pos_status: dict[int, dict[str, Any]] = {}
    witnesses_pts: list[str] = [pt0]
    cpsat_calls = 0

    for pos in unknown_positions:
        ch0 = pt0[pos]
        j = inv_perm[pos]
        is_primer = (j < lag) if direction == "fwd" else (j >= n - lag)

        # 1) Check if an already-discovered witness already disagrees at `pos`!
        alt_found = None
        for pt_w in witnesses_pts[1:]:
            if pt_w[pos] != ch0:
                alt_found = pt_w[pos]
                break
        if alt_found is not None:
            pos_status[pos] = {
                "pos_1based": pos + 1,
                "status": "NON_FORCED",
                "witness_letter": ch0,
                "alt_letter": alt_found,
                "reason": "cached_witness",
                "in_primer": is_primer,
            }
            continue

        # 2) If `pos` is in the primer window, flipping primer[t] directly yields an alternative!
        if is_primer:
            t_pr = j if direction == "fwd" else j - (n - lag)
            alt_pr_ch = witness0_alpha[(witness0_alpha.index(witness0_primer[t_pr]) + 1) % m_size]
            alt_primer = witness0_primer[:t_pr] + alt_pr_ch + witness0_primer[t_pr + 1 :]
            ok_alt, pt_alt = verify_witness_independent(
                ct_str, cribs, witness0_alpha, alt_primer, perm, direction, lag, mode
            )
            assert ok_alt and pt_alt[pos] != ch0
            pos_status[pos] = {
                "pos_1based": pos + 1,
                "status": "NON_FORCED",
                "witness_letter": ch0,
                "alt_letter": pt_alt[pos],
                "reason": "free_primer_slot",
                "in_primer": True,
            }
            continue

        # 3) Ask CP-SAT if there exists any valid solution with plaintext[pos] != ch0
        cpsat_calls += 1
        res = solve_cpsat_instance(
            ct_idx, cribs_idx, perm, direction, lag, mode,
            m_size=m_size, time_limit_s=per_pos_time_s, num_workers=num_workers,
            forbid_at_pos=(pos, c2i[ch0]),
        )
        if res["status"] == "UNSAT":
            pos_status[pos] = {
                "pos_1based": pos + 1,
                "status": "FORCED",
                "witness_letter": ch0,
                "alt_letter": None,
                "reason": "proven_unsat",
                "in_primer": False,
                "elapsed_s": res["elapsed_s"],
            }
        elif res["status"] == "SAT":
            alt_alpha = "".join(alpha_chars[i] for i in res["alphabet_idx"])
            alt_primer = "".join(alpha_chars[i] for i in res["primer_idx"])
            ok_alt, pt_alt = verify_witness_independent(
                ct_str, cribs, alt_alpha, alt_primer, perm, direction, lag, mode
            )
            assert ok_alt and pt_alt[pos] != ch0, f"Alt witness failed verification at pos {pos+1}!"
            witnesses_pts.append(pt_alt)
            pos_status[pos] = {
                "pos_1based": pos + 1,
                "status": "NON_FORCED",
                "witness_letter": ch0,
                "alt_letter": pt_alt[pos],
                "reason": "cpsat_alt_witness",
                "in_primer": False,
                "elapsed_s": res["elapsed_s"],
            }
        else:
            pos_status[pos] = {
                "pos_1based": pos + 1,
                "status": "UNKNOWN",
                "witness_letter": ch0,
                "alt_letter": None,
                "reason": f"timeout_{res['raw_status']}",
                "in_primer": False,
                "elapsed_s": res["elapsed_s"],
            }

    # Build partial reading string (known cribs + FORCED unknown letters, '?' elsewhere)
    partial_chars = []
    forced_list = []
    unknown_undetermined = []
    for i in range(n):
        if i in cribs:
            partial_chars.append(cribs[i])
        else:
            st = pos_status[i]
            if st["status"] == "FORCED":
                partial_chars.append(st["witness_letter"])
                forced_list.append((i + 1, st["witness_letter"]))
            else:
                partial_chars.append("?")
                if st["status"] == "UNKNOWN":
                    unknown_undetermined.append(i + 1)

    return {
        "n_forced": len(forced_list),
        "n_non_forced": sum(1 for s in pos_status.values() if s["status"] == "NON_FORCED"),
        "n_unknown_timeout": len(unknown_undetermined),
        "cpsat_calls": cpsat_calls,
        "forced_letters_1based": forced_list,
        "timeout_positions_1based": unknown_undetermined,
        "partial_reading": "".join(partial_chars),
        "witness0_pt": pt0,
        "details": [pos_status[p] for p in unknown_positions],
    }


# ===========================================================================
# 4. Pre-K4 Verification Suite (Small Oracle, Synthetic Controls, Known UNSAT)
# ===========================================================================

def run_verification_suite(trans_map: dict[str, list[int]]) -> dict[str, Any]:
    report: dict[str, Any] = {}

    # --- Check 1: Small alphabet M=6 exhaustive brute-force oracle ---
    m_small = 6
    alpha6 = "ABCDEF"
    c2i6 = {c: i for i, c in enumerate(alpha6)}
    small_cases = [
        # (name, n, perm, dir, lag, mode, true_alpha, true_primer, pt, crib_positions, expect_sat)
        ("small_fwd_crib_in_primer_Vig", 10, [2, 0, 5, 1, 7, 3, 9, 4, 8, 6], "fwd", 2, "Vig",
         "CFABED", "DE", "ABECDFABDC", [0, 2, 3, 5, 6, 8], True),
        ("small_rev_multi_sol_Beau", 10, [1, 4, 0, 7, 2, 9, 3, 6, 5, 8], "rev", 2, "Beau",
         "EDCBFA", "AC", "FCABDEFBAC", [0, 3, 5, 8], True),
        ("small_fwd_unsat_VarBeau", 10, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "fwd", 1, "VarBeau",
         "ABCDEF", "A", "ABCDEFABCD", [0, 1, 2, 3, 4, 5, 6, 7], False),
    ]
    small_results = []
    for name, n, perm, direction, lag, mode, t_alpha, t_primer, pt, cpos, expect_sat in small_cases:
        ct = indep_encrypt_trans_sub_ct_autokey(pt, t_alpha, t_primer, perm, direction, lag, mode)
        cribs = {p: pt[p] for p in cpos}
        if not expect_sat:
            # Corrupt one crib to force UNSAT
            cribs[cpos[-1]] = alpha6[(c2i6[cribs[cpos[-1]]] + 1) % m_small]

        # Exhaustive brute-force over all 6! = 720 alphabets and 6^lag primers
        bf_pts: set[str] = set()
        for al_tup in itertools.permutations(alpha6):
            al_s = "".join(al_tup)
            # Check non-primer cribs first for speed
            inv_p = [0] * n
            for j, p in enumerate(perm):
                inv_p[p] = j
            rk = {ch: i for i, ch in enumerate(al_s)}
            ok_np = True
            for p, pch in cribs.items():
                j = inv_p[p]
                if (direction == "fwd" and j < lag) or (direction == "rev" and j >= n - lag):
                    continue
                k_ch = ct[j - lag] if direction == "fwd" else ct[j + lag]
                rc, rkk = rk[ct[j]], rk[k_ch]
                rm = (rc - rkk) % m_small if mode == "Vig" else ((rkk - rc) % m_small if mode == "Beau" else (rc + rkk) % m_small)
                if al_s[rm] != pch:
                    ok_np = False
                    break
            if not ok_np:
                continue
            for pr_tup in itertools.product(alpha6, repeat=lag):
                pr_s = "".join(pr_tup)
                pt_dec = indep_decrypt_trans_sub_ct_autokey(ct, al_s, pr_s, perm, direction, lag, mode)
                if all(pt_dec[p] == ch for p, ch in cribs.items()):
                    bf_pts.add(pt_dec)

        bf_sat = len(bf_pts) > 0
        bf_forced = []
        if bf_sat:
            for i in range(n):
                if i not in cribs:
                    vals = {s[i] for s in bf_pts}
                    if len(vals) == 1:
                        bf_forced.append((i + 1, next(iter(vals))))

        # CP-SAT solver
        ct_i = [c2i6[c] for c in ct]
        cr_i = {p: c2i6[c] for p, c in cribs.items()}
        cp_res = solve_cpsat_instance(ct_i, cr_i, perm, direction, lag, mode, m_size=m_small, time_limit_s=10.0, num_workers=2)
        assert (cp_res["status"] == "SAT") == bf_sat, f"Small oracle SAT mismatch on {name}!"
        cp_forced = []
        if cp_res["status"] == "SAT":
            w_al = "".join(alpha6[i] for i in cp_res["alphabet_idx"])
            w_pr = "".join(alpha6[i] for i in cp_res["primer_idx"])
            fl = prove_forced_unknown_letters(
                ct, cribs, perm, direction, lag, mode, alpha6, w_al, w_pr, per_pos_time_s=10.0, num_workers=2
            )
            cp_forced = fl["forced_letters_1based"]
            assert cp_forced == bf_forced, f"Small oracle forced mismatch on {name}: {cp_forced} vs {bf_forced}"
            # Ensure true unknown letters are never excluded
            if expect_sat:
                for pos1, ch in cp_forced:
                    assert pt[pos1 - 1] == ch
        small_results.append({
            "name": name, "bf_sat": bf_sat, "cp_status": cp_res["status"],
            "n_bf_plaintexts": len(bf_pts), "forced_exact_match": (cp_forced == bf_forced),
            "forced": cp_forced,
        })
    report["small_oracle_M6"] = small_results

    # --- Check 2: Blind 97-char synthetic positives (M=26) ---
    rng = random.Random(20261207)
    base_eng = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHANNE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(base_eng) == 97
    synth_cases = [
        ("synth1_cribs_in_primer_amsco_w6", "amsco_w6_s2_chk_324501", "fwd", 12, "VarBeau"),
        ("synth2_multi_key_rail_r20_o30", "rail_r20_o30", "rev", 12, "VarBeau"),
    ]
    synth_results = []
    for name, tname, direction, lag, mode in synth_cases:
        perm = trans_map[tname]
        al_list = list(STD_ALPHABET)
        rng.shuffle(al_list)
        t_alpha = "".join(al_list)
        t_primer = "".join(rng.choice(STD_ALPHABET) for _ in range(lag))
        ct = indep_encrypt_trans_sub_ct_autokey(base_eng, t_alpha, t_primer, perm, direction, lag, mode)
        ct_i = [STD_ALPHABET.index(c) for c in ct]
        cr_i = {p: STD_ALPHABET.index(c) for p, c in CRIB_CHARS.items()}

        # Count cribs in primer
        inv_p = [0] * N_K4
        for j, p in enumerate(perm):
            inv_p[p] = j
        n_cribs_in_primer = sum(
            1 for p in CRIB_CHARS if (inv_p[p] < lag if direction == "fwd" else inv_p[p] >= N_K4 - lag)
        )

        cp_res = solve_cpsat_instance(ct_i, cr_i, perm, direction, lag, mode, m_size=26, time_limit_s=20.0, num_workers=2)
        assert cp_res["status"] == "SAT", f"Synthetic positive {name} returned {cp_res['status']}!"
        w_al = "".join(STD_ALPHABET[i] for i in cp_res["alphabet_idx"])
        w_pr = "".join(STD_ALPHABET[i] for i in cp_res["primer_idx"])
        ok, pt_rec = verify_witness_independent(ct, CRIB_CHARS, w_al, w_pr, perm, direction, lag, mode)
        assert ok, f"Synthetic positive {name} failed independent 97/97 re-encryption!"

        fl = prove_forced_unknown_letters(
            ct, CRIB_CHARS, perm, direction, lag, mode, STD_ALPHABET, w_al, w_pr,
            per_pos_time_s=5.0, num_workers=2,
        )
        # Critical invariant: NO forced letter may contradict true plaintext!
        wrong_forced = [(p1, ch, base_eng[p1 - 1]) for p1, ch in fl["forced_letters_1based"] if base_eng[p1 - 1] != ch]
        assert not wrong_forced, f"CRITICAL: True unknown letter excluded in {name}: {wrong_forced}"
        synth_results.append({
            "name": name, "trans": tname, "dir": direction, "lag": lag, "mode": mode,
            "cribs_in_primer": n_cribs_in_primer,
            "cp_status": cp_res["status"], "solve_s": cp_res["elapsed_s"],
            "reenc_97_ok": ok,
            "n_forced": fl["n_forced"], "n_non_forced": fl["n_non_forced"],
            "n_timeout": fl["n_unknown_timeout"],
            "true_unknown_preserved": True,
        })
    report["synthetic_97char_M26"] = synth_results

    # --- Check 3: Known UNSAT real-K4 setting ---
    k4_ct_i = [STD_ALPHABET.index(c) for c in K4_CIPHERTEXT]
    k4_cr_i = {p: STD_ALPHABET.index(c) for p, c in CRIB_CHARS.items()}
    unsat_perm = trans_map["identity"]
    unsat_res = solve_cpsat_instance(k4_ct_i, k4_cr_i, unsat_perm, "fwd", 1, "Vig", m_size=26, time_limit_s=10.0, num_workers=2)
    assert unsat_res["status"] == "UNSAT", f"Known UNSAT identity/fwd/L=1/Vig returned {unsat_res['status']}!"
    report["known_unsat_k4"] = {
        "setting": "identity|Trans->Sub|fwd|L=1|Vig",
        "status": unsat_res["status"],
        "elapsed_s": unsat_res["elapsed_s"],
    }
    return report


# ===========================================================================
# 5. Load 47 Target Settings & Transpositions
# ===========================================================================

def load_47_targets() -> list[dict[str, Any]]:
    rows = []
    with open(TSV_47_PATH, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        for idx, line in enumerate(f, start=1):
            parts = line.strip().split("\t")
            if len(parts) < 9:
                continue
            row = {
                "tsv_row": idx,
                "trans": parts[0],
                "order": parts[1],
                "dir": parts[2],
                "lag": int(parts[3]),
                "mode": parts[4],
                "num_eqs": int(parts[5]),
                "k": int(parts[6]),
                "d": int(parts[7]),
                "n_gf2": int(parts[8]),
            }
            assert row["order"] == "Trans->Sub"
            rows.append(row)
    assert len(rows) == 47
    # Priority order: num_eqs descending, tie-break TSV order
    rows.sort(key=lambda r: (-r["num_eqs"], r["tsv_row"]))
    return rows


def load_needed_transpositions(needed_names: set[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    with open(TRANS_BANK_PATH, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if not t:
                continue
            name, vals = t.split("\t")
            if name in needed_names:
                perm = [int(x) for x in vals.split(",")]
                assert len(perm) == N_K4 and sorted(perm) == list(range(N_K4))
                out[name] = perm
    missing = needed_names - set(out.keys())
    assert not missing, f"Missing transpositions: {missing}"
    return out


# ===========================================================================
# 6. Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solve-time", type=float, default=15.0, help="CP-SAT time limit per setting (s)")
    parser.add_argument("--forced-time", type=float, default=6.0, help="CP-SAT time limit per unknown pos (s)")
    parser.add_argument("--workers", type=int, default=2, help="CP-SAT search workers (<=2)")
    args = parser.parse_args()

    t_global = time.perf_counter()
    targets = load_47_targets()
    needed = {r["trans"] for r in targets} | {"identity"}
    trans_map = load_needed_transpositions(needed)

    print("=== [Phase 1] Pre-K4 Independent Verification Suite ===", flush=True)
    verif = run_verification_suite(trans_map)
    for sc in verif["small_oracle_M6"]:
        print(f"  Small M=6 {sc['name']}: bf_sat={sc['bf_sat']} cp={sc['cp_status']} forced_match={sc['forced_exact_match']} forced={sc['forced']}", flush=True)
    for sy in verif["synthetic_97char_M26"]:
        print(f"  Synth M=26 {sy['name']}: cp={sy['cp_status']} ({sy['solve_s']}s) cribs_in_primer={sy['cribs_in_primer']} forced={sy['n_forced']} non_forced={sy['n_non_forced']} timeout={sy['n_timeout']} reenc97={sy['reenc_97_ok']}", flush=True)
    print(f"  Known UNSAT K4: {verif['known_unsat_k4']}", flush=True)

    print(f"\n=== [Phase 2] Solving 47 Residual K4 Settings (solve_time={args.solve_time}s, workers={args.workers}) ===", flush=True)
    k4_ct_i = [STD_ALPHABET.index(c) for c in K4_CIPHERTEXT]
    k4_cr_i = {p: STD_ALPHABET.index(c) for p, c in CRIB_CHARS.items()}

    # Load any existing checkpoint entries if resuming
    done_keys: dict[str, dict[str, Any]] = {}
    if CHECKPOINT_JSONL.exists():
        for line in CHECKPOINT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_keys[obj["setting_id"]] = obj

    results: list[dict[str, Any]] = []
    for prio_idx, row in enumerate(targets, start=1):
        sid = f"{row['trans']}|{row['order']}|{row['dir']}|L={row['lag']}|{row['mode']}"
        if sid in done_keys:
            results.append(done_keys[sid])
            print(f"  [{prio_idx:02d}/47] (cached) {sid} -> {done_keys[sid]['status']}", flush=True)
            continue

        perm = trans_map[row["trans"]]
        res = solve_cpsat_instance(
            k4_ct_i, k4_cr_i, perm, row["dir"], row["lag"], row["mode"],
            m_size=26, time_limit_s=args.solve_time, num_workers=args.workers,
        )
        entry: dict[str, Any] = {
            "prio": prio_idx,
            "tsv_row": row["tsv_row"],
            "setting_id": sid,
            "trans": row["trans"],
            "order": row["order"],
            "dir": row["dir"],
            "lag": row["lag"],
            "mode": row["mode"],
            "num_eqs": row["num_eqs"],
            "k": row["k"],
            "d": row["d"],
            "n_gf2": row["n_gf2"],
            "status": res["status"],
            "raw_status": res["raw_status"],
            "solve_elapsed_s": res["elapsed_s"],
            "branches": res["branches"],
            "conflicts": res["conflicts"],
        }
        if res["status"] == "SAT":
            w_al = "".join(STD_ALPHABET[i] for i in res["alphabet_idx"])
            w_pr = "".join(STD_ALPHABET[i] for i in res["primer_idx"])
            ok_v, pt_v = verify_witness_independent(
                K4_CIPHERTEXT, CRIB_CHARS, w_al, w_pr, perm, row["dir"], row["lag"], row["mode"]
            )
            assert ok_v, f"Witness for {sid} failed independent 97/97 re-encryption!"
            fl = prove_forced_unknown_letters(
                K4_CIPHERTEXT, CRIB_CHARS, perm, row["dir"], row["lag"], row["mode"],
                STD_ALPHABET, w_al, w_pr, per_pos_time_s=args.forced_time, num_workers=args.workers,
            )
            entry["witness_alphabet"] = w_al
            entry["witness_primer"] = w_pr
            entry["witness_pt"] = pt_v
            entry["reenc_97_verified"] = ok_v
            entry["forced_analysis"] = fl
            print(
                f"  [{prio_idx:02d}/47] eq={row['num_eqs']} {sid} -> SAT ({res['elapsed_s']}s) | "
                f"forced={fl['n_forced']}/73 non_forced={fl['n_non_forced']}/73 timeout={fl['n_unknown_timeout']}/73",
                flush=True,
            )
        else:
            print(
                f"  [{prio_idx:02d}/47] eq={row['num_eqs']} {sid} -> {res['status']} ({res['elapsed_s']}s, branches={res['branches']})",
                flush=True,
            )

        with open(CHECKPOINT_JSONL, "a", encoding="utf-8") as cf:
            cf.write(json.dumps(entry) + "\n")
        results.append(entry)

    # Aggregate forced letters across SAT settings
    sat_entries = [r for r in results if r["status"] == "SAT"]
    unsat_entries = [r for r in results if r["status"] == "UNSAT"]
    unk_entries = [r for r in results if r["status"] == "UNKNOWN"]

    forced_by_pos: dict[int, Counter] = {}
    for e in sat_entries:
        for p1, ch in e["forced_analysis"]["forced_letters_1based"]:
            forced_by_pos.setdefault(p1, Counter())[ch] += 1

    total_elapsed = round(time.perf_counter() - t_global, 2)
    summary = {
        "verification": verif,
        "counts": {
            "total": len(results),
            "SAT": len(sat_entries),
            "UNSAT": len(unsat_entries),
            "UNKNOWN": len(unk_entries),
        },
        "forced_letters_across_sat_settings": {
            str(p1): dict(cnt) for p1, cnt in sorted(forced_by_pos.items())
        },
        "total_elapsed_s": total_elapsed,
        "results": results,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sha = hashlib.sha256(SUMMARY_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {total_elapsed}s: SAT={len(sat_entries)} UNSAT={len(unsat_entries)} UNKNOWN={len(unk_entries)} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
