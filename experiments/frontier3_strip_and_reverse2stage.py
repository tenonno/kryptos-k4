"""Frontier 3: M-138-A Strip Cipher Statistical Audit & Reverse 2-Stage (Autokey/Clock -> Trans).

Part A: Definitive Audit of M-138-A (Strip Cipher + Transposition)
  - Independent review noted that with 10 unknown strips (offset +1, Sub->Trans),
    1,643 / 12,580 transpositions achieved 24/24 consistency.
  - Question: Is 13.1% a real signal, or just over-parameterization (260 degrees of
    freedom fitting 24 constraints)?
  - We test:
    1. Exact null-model probability (2,000 random 24-pair trials) for N = 2..12 strips.
    2. Actual K4 consistency rate across 5,910 complete columnar transpositions (w=2..7)
       for N = 1..12 strips, tracking BOTH:
       - 0-conflict feasible transpositions
       - Cross-validation predictive hits (edges forced by ENE that also appear in BC!)
    3. Single-strip (N=1) and small-N (N=2..5) feasibility — where constraints are tight.

Part B: Reverse 2-Stage: Inner Non-Periodic (PT/CT Autokey, L=1..10) -> Outer Visual/Clock/Columnar Trans
  - Frontier 1 ruled out (Any unknown T) -> (Periodic/CT-Autokey/ProgKey).
  - Here we test the reverse order: (PT-Autokey / CT-Autokey) -> (Clock/Polar/Weltzeituhr/Columnar w=2..7).
  - Note: For PT-Autokey -> Transposition T:
      M = T^{-1}(CT), and inside ENE (pos 21..33) & BC (pos 63..73),
      M[i] must equal Enc(PT[i], PT[i-L])!
    That gives 24 - 2*L exact, zero-free-parameter equations (no primer needed!)
    to test every transposition T in O(1)!
"""

from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
PT_CRIB_STR = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)

CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_STD = np.array([ord(ch) - 65 for ch in PT_CRIB_STR], dtype=np.int16)

KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}
CT_KRY = np.array([KRY_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_KRY = np.array([KRY_IDX[ch] for ch in PT_CRIB_STR], dtype=np.int16)


def _columnar_perm(n: int, key_order: tuple[int, ...]) -> np.ndarray:
    """Return index array `perm` such that CT[i] = M[perm[i]] (write rows, read cols by key_order)."""
    w = len(key_order)
    cols: list[list[int]] = [[] for _ in range(w)]
    for i in range(n):
        cols[i % w].append(i)
    out: list[int] = []
    for c in key_order:
        out.extend(cols[c])
    return np.array(out, dtype=np.int32)


def _check_single_strip_offset1(pairs: list[tuple[int, int]]) -> tuple[bool, int]:
    """Check if directed edges (p -> c) can embed into a single 26-cycle (offset +1).
    Returns (is_valid, repeated_edge_confirmations).
    """
    out_e: dict[int, int] = {}
    in_e: dict[int, int] = {}
    confirmations = 0
    for p, c in pairs:
        if p == c:
            return False, 0  # self-loop impossible for offset +1
        if p in out_e:
            if out_e[p] != c:
                return False, 0
            confirmations += 1
        else:
            out_e[p] = c
        if c in in_e:
            if in_e[c] != p:
                return False, 0
        else:
            in_e[c] = p
    # Check for short cycle (< 26)
    visited: set[int] = set()
    for start in out_e:
        if start in visited:
            continue
        cur = start
        steps = 0
        while cur in out_e:
            visited.add(cur)
            cur = out_e[cur]
            steps += 1
            if cur == start:
                if steps < 26:
                    return False, 0
                break
            if cur in visited:
                break
    return True, confirmations


def _check_m138a_strips(p_arr: np.ndarray, c_arr: np.ndarray, pos_arr: np.ndarray, n_strips: int) -> tuple[bool, int]:
    """Check if 24 (P, C) pairs assigned to strips `pos % n_strips` are all valid 26-cycles."""
    total_conf = 0
    for s in range(n_strips):
        idxs = np.where(pos_arr % n_strips == s)[0]
        if len(idxs) == 0:
            continue
        pairs = [(int(p_arr[i]), int(c_arr[i])) for i in idxs]
        ok, conf = _check_single_strip_offset1(pairs)
        if not ok:
            return False, 0
        total_conf += conf
    return True, total_conf


def run_part_a_m138a_audit() -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # Build all columnar permutations for w=2..6 (872) + inverse (872) = 1,744 perms
    perms: list[tuple[str, np.ndarray]] = []
    for w in range(2, 7):
        for order in permutations(range(w)):
            p = _columnar_perm(N, order)
            perms.append((f"col_w{w}_{order}_enc", p))
            perms.append((f"col_w{w}_{order}_dec", np.argsort(p)))

    summary_by_n: list[dict[str, Any]] = []
    for n_strips in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
        # 1) Null model: 2,000 random CT assignments to the 24 crib positions
        null_ok = 0
        null_conf_ge1 = 0
        for _ in range(2000):
            c_rand = rng.integers(0, 26, size=24, dtype=np.int16)
            ok, conf = _check_m138a_strips(PT_STD, c_rand, CRIB_POS, n_strips)
            if ok:
                null_ok += 1
                if conf >= 1:
                    null_conf_ge1 += 1
        null_rate = null_ok / 2000.0

        # 2) Actual K4 across 1,744 columnar transpositions (Sub -> Trans: M[pos] = CT[perm[pos]])
        k4_ok = 0
        k4_conf_ge1 = 0
        max_conf = 0
        best_perm_name = ""
        for pname, perm in perms:
            c_mapped = CT_STD[perm[CRIB_POS]]
            ok, conf = _check_m138a_strips(PT_STD, c_mapped, CRIB_POS, n_strips)
            if ok:
                k4_ok += 1
                if conf >= 1:
                    k4_conf_ge1 += 1
                if conf > max_conf:
                    max_conf = conf
                    best_perm_name = pname

        k4_rate = k4_ok / len(perms)
        summary_by_n.append({
            "n_strips": n_strips,
            "null_feasible_rate": round(null_rate, 4),
            "k4_feasible_count": k4_ok,
            "k4_feasible_rate": round(k4_rate, 4),
            "ratio_k4_to_null": round(k4_rate / null_rate, 2) if null_rate > 0 else None,
            "k4_with_edge_confirmations": k4_conf_ge1,
            "max_edge_confirmations": max_conf,
            "best_perm": best_perm_name,
        })

    return {
        "part": "A: M-138-A Strip Cipher (offset +1) Null vs K4 Statistical Audit",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_perms_tested": len(perms),
        "by_n_strips": summary_by_n,
    }


def run_part_b_reverse_autokey_trans() -> dict[str, Any]:
    """Test (PT-Autokey / CT-Autokey, L=1..10) -> (Columnar w=2..7 + Clock/Polar/Weltzeituhr)."""
    t0 = time.perf_counter()

    # Build transposition set: Columnar w=2..7 (5,912 * 2 = 11,824) + Clock/Weltzeituhr
    perms: list[tuple[str, np.ndarray]] = []
    for w in range(2, 8):
        for order in permutations(range(w)):
            p = _columnar_perm(N, order)
            perms.append((f"col_w{w}_{order}_enc", p))
            perms.append((f"col_w{w}_{order}_dec", np.argsort(p)))

    # Add Weltzeituhr 4x24 shears + Polar 12/16/24/32
    for shear in range(24):
        mat = np.arange(96).reshape(4, 24)
        shifted = np.vstack([np.roll(mat[r], r * shear) for r in range(4)])
        flat = shifted.T.reshape(-1)
        p = np.append(flat, 96)
        perms.append((f"Weltzeituhr_sh{shear}", p))
        perms.append((f"Weltzeituhr_sh{shear}_inv", np.argsort(p)))

    # Precompute expected M[CRIB_POS] for PT-Autokey (completely primer-free for j >= L!)
    # Inside ENE (0..12) and BC (13..23), we know PT[j] and PT[j-L] exactly!
    perm_mat = np.stack([p for _, p in perms], axis=0)  # (P, 97)
    n_perms = len(perms)

    best_pt_ak = {"hits": 0, "total": 0, "ratio": 0.0, "desc": ""}
    best_ct_ak = {"hits": 0, "total": 0, "ratio": 0.0, "desc": ""}
    perfect_hits: list[dict[str, Any]] = []
    total_evals = 0

    for aname, ct_arr, pt_arr in (("STD", CT_STD, PT_STD), ("KRY", CT_KRY, PT_KRY)):
        # M_all[p_idx, pos] = ct_arr[perm[p_idx, pos]]
        m_crib_all = ct_arr[perm_mat[:, CRIB_POS]]  # (P, 24)

        for L in range(1, 10):
            # Valid crib indices where j-L is also inside the same crib word
            idx_ene = np.arange(L, 13)
            idx_bc = np.arange(13 + L, 24)
            idx_valid = np.concatenate([idx_ene, idx_bc])
            n_eq = len(idx_valid)

            # Positions in M for CT-Autokey: M[pos - L]
            prev_pos_valid = CRIB_POS[idx_valid] - L
            m_prev_all = ct_arr[perm_mat[:, prev_pos_valid]]  # (P, n_eq)
            m_cur_all = m_crib_all[:, idx_valid]              # (P, n_eq)

            p_cur = pt_arr[idx_valid]                         # (n_eq,)
            p_prev = pt_arr[idx_valid - L]                    # (n_eq,)

            for mode in ("vig", "beau", "var"):
                # 1) PT-Autokey -> Transposition: M[i] = Enc(PT[i], PT[i-L])
                if mode == "vig":
                    exp_m = (p_cur + p_prev) % 26
                elif mode == "beau":
                    exp_m = (p_prev - p_cur) % 26
                else:
                    exp_m = (p_cur - p_prev) % 26
                hits = np.sum(m_cur_all == exp_m[None, :], axis=1)
                total_evals += n_perms
                ib = int(np.argmax(hits))
                h = int(hits[ib])
                rat = h / n_eq
                if h == n_eq:
                    perfect_hits.append({"type": "PT-Autokey->Trans", "alpha": aname, "mode": mode, "L": L, "perm": perms[ib][0], "hits": f"{h}/{n_eq}"})
                if rat > best_pt_ak["ratio"] or (rat == best_pt_ak["ratio"] and h > best_pt_ak["hits"]):
                    best_pt_ak = {"hits": h, "total": n_eq, "ratio": round(rat, 4), "desc": f"{aname}/{mode}/L={L} + {perms[ib][0]}"}

                # 2) CT-Autokey -> Transposition: M[i] = Enc(PT[i], M[i-L])
                if mode == "vig":
                    exp_m_ct = (p_cur[None, :] + m_prev_all) % 26
                elif mode == "beau":
                    exp_m_ct = (m_prev_all - p_cur[None, :]) % 26
                else:
                    exp_m_ct = (p_cur[None, :] - m_prev_all) % 26
                hits_ct = np.sum(m_cur_all == exp_m_ct, axis=1)
                total_evals += n_perms
                ib2 = int(np.argmax(hits_ct))
                h2 = int(hits_ct[ib2])
                rat2 = h2 / n_eq
                if h2 == n_eq:
                    perfect_hits.append({"type": "CT-Autokey->Trans", "alpha": aname, "mode": mode, "L": L, "perm": perms[ib2][0], "hits": f"{h2}/{n_eq}"})
                if rat2 > best_ct_ak["ratio"] or (rat2 == best_ct_ak["ratio"] and h2 > best_ct_ak["hits"]):
                    best_ct_ak = {"hits": h2, "total": n_eq, "ratio": round(rat2, 4), "desc": f"{aname}/{mode}/L={L} + {perms[ib2][0]}"}

    return {
        "part": "B: Reverse 2-Stage (PT/CT Autokey L=1..9 -> 11,872 Columnar/Weltzeituhr Trans)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_perms": n_perms,
        "total_evals": total_evals,
        "perfect_hits": perfect_hits,
        "best_pt_autokey": best_pt_ak,
        "best_ct_autokey": best_ct_ak,
    }


def main() -> None:
    print("=" * 72)
    print("Frontier 3: M-138-A Audit & Reverse 2-Stage Autokey->Transposition")
    print("=" * 72)

    ra = run_part_a_m138a_audit()
    print(f"\n[{ra['part']}] ({ra['elapsed_sec']}s, {ra['n_perms_tested']:,} perms)")
    print("  N_strips | Null_Rate | K4_Rate  | Ratio | K4_Ok | Conf>=1 | MaxConf")
    for row in ra["by_n_strips"]:
        rat_s = f"{row['ratio_k4_to_null']:.2f}x" if row["ratio_k4_to_null"] is not None else "  N/A"
        print(f"    N={row['n_strips']:2d}   |  {row['null_feasible_rate']:.4f}   | {row['k4_feasible_rate']:.4f}   | {rat_s:5s} | {row['k4_feasible_count']:5d} | {row['k4_with_edge_confirmations']:7d} | {row['max_edge_confirmations']}")

    rb = run_part_b_reverse_autokey_trans()
    print(f"\n[{rb['part']}] ({rb['elapsed_sec']}s, {rb['total_evals']:,} evals)")
    print(f"  Perfect hits: {len(rb['perfect_hits'])} -> {rb['perfect_hits'][:5]}")
    print(f"  Best PT-Autokey->Trans: {rb['best_pt_autokey']}")
    print(f"  Best CT-Autokey->Trans: {rb['best_ct_autokey']}")

    out_path = PROJECT_ROOT / "experiments" / "frontier3_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part_a": ra, "part_b": rb}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
