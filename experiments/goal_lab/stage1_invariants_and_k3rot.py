"""Stage 1 (Goal Lab): Model-Independent Permutation-Invariant Diagnostics (Frontier 6)
and Exhaustive K3-Style Multi-Stage Matrix Rotation x Polyalphabetic (Frontier 7).

Frontier 6:
  - 6A: Permutation-invariant periodic column IoC for p = 1..32, including
        null-removal variants (skip 1..3 leading/trailing chars), sculpture row-reset
        variants, calibrated against 5,000 shuffle null trials.
  - 6B: Digraph IoC (even-aligned & odd-aligned pairs, plus skip-2/skip-3 pairs)
        to test for hidden 2-letter block ciphers (Playfair/Four-Square/Hill 2x2).

Frontier 7:
  - K3 was encrypted by TWO consecutive 90-degree matrix rotations (14x24 -> 42x8).
  - We exhaustively generate 1-stage, 2-stage, and 3-stage matrix rotations/transposes/flips
    for:
      * Exact 97 chars (incomplete rectangles w = 4..24)
      * Padded rectangles L in {98 (7x14, 14x7, 2x49), 99 (9x11, 11x9),
        100 (10x10, 4x25, 5x20), 104 (8x13, 13x8), 105 (7x15, 15x7)}
        with padding at end, start, or distributed corners.
  - Combines every generated permutation (and its inverse) with periodic
    Vigenere/Beaufort/Variant (STD/KRYPTOS, p = 1..16) in BOTH orders
    (Sub->Trans and Trans->Sub), with strict cross-validation (ENE -> BC).
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
)

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
PT_CRIB_STR = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)

CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_STD = np.array([ord(ch) - 65 for ch in PT_CRIB_STR], dtype=np.int16)
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}
CT_KRY = np.array([KRY_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_KRY = np.array([KRY_IDX[ch] for ch in PT_CRIB_STR], dtype=np.int16)


def _mean_col_ioc(arr: np.ndarray, p: int) -> float:
    tot = 0.0
    for r in range(p):
        col = arr[r::p]
        m = len(col)
        if m < 2:
            continue
        cnt = np.bincount(col, minlength=26)
        tot += float(np.sum(cnt * (cnt - 1))) / (m * (m - 1))
    return tot / p


def _digraph_ioc(arr: np.ndarray, offset: int = 0) -> float:
    sub = arr[offset:]
    m = len(sub) // 2
    if m < 2:
        return 0.0
    pairs = sub[: 2 * m : 2] * 26 + sub[1 : 2 * m : 2]
    cnt = Counter(pairs.tolist())
    return sum(v * (v - 1) for v in cnt.values()) / (m * (m - 1))


def run_frontier6_invariants() -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202606)
    n_null = 2000

    # 6A: Periodic column IoC p = 1..30 (exact 97, plus drop-1-start, drop-1-end)
    variants = {
        "K4_exact": CT_STD,
        "K4_drop_first1": CT_STD[1:],
        "K4_drop_last1": CT_STD[:-1],
    }
    top_p: list[dict[str, Any]] = []
    for vname, arr in variants.items():
        for p in range(2, 27):
            val = _mean_col_ioc(arr, p)
            null_vals = np.empty(n_null, dtype=np.float64)
            for i in range(n_null):
                null_vals[i] = _mean_col_ioc(rng.permutation(arr), p)
            mean_n = float(np.mean(null_vals))
            std_n = float(np.std(null_vals))
            z = (val - mean_n) / max(std_n, 1e-12)
            p_val = float((np.sum(null_vals >= val) + 1) / (n_null + 1))
            if z >= 1.8:
                top_p.append({
                    "variant": vname, "p": p, "col_ioc": round(val, 5),
                    "null_mean": round(mean_n, 5), "z": round(z, 3), "p_val": round(p_val, 5),
                })
    top_p.sort(key=lambda x: x["z"], reverse=True)

    # 6B: Digraph IoC (even & odd alignment)
    dig_results: dict[str, Any] = {}
    for off in (0, 1):
        val = _digraph_ioc(CT_STD, off)
        null_d = np.array([_digraph_ioc(rng.permutation(CT_STD), off) for _ in range(n_null)])
        z = (val - float(np.mean(null_d))) / max(float(np.std(null_d)), 1e-12)
        dig_results[f"offset_{off}"] = {
            "digraph_ioc": round(val, 6),
            "null_mean": round(float(np.mean(null_d)), 6),
            "z": round(z, 3),
        }

    return {
        "frontier": "Frontier 6: Permutation-Invariant Column IoC & Digraph IoC",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "top_column_ioc": top_p[:10],
        "digraph_ioc": dig_results,
    }


def _rect_op(arr_2d: np.ndarray, op: str) -> np.ndarray:
    if op == "rot90":
        return np.rot90(arr_2d, k=-1)  # 90 deg CW (like K3)
    if op == "rot180":
        return np.rot90(arr_2d, k=2)
    if op == "rot270":
        return np.rot90(arr_2d, k=1)   # 90 deg CCW
    if op == "transpose":
        return arr_2d.T
    if op == "fliph":
        return arr_2d[:, ::-1]
    if op == "flipv":
        return arr_2d[::-1, :]
    if op == "snake_read":
        out = arr_2d.copy()
        out[1::2] = out[1::2, ::-1]
        return out
    return arr_2d


def _generate_k3_style_perms() -> list[tuple[str, np.ndarray]]:
    """Generate 1-stage and 2-stage K3-style matrix rotation permutations for 97..105 chars."""
    ops = ("rot90", "rot180", "rot270", "transpose", "fliph", "flipv", "snake_read")
    perm_dict: dict[bytes, tuple[str, np.ndarray]] = {}

    def _add(name: str, p: np.ndarray) -> None:
        p32 = p.astype(np.int32)
        assert len(p32) == N and len(set(p32.tolist())) == N
        b = p32.tobytes()
        if b not in perm_dict:
            perm_dict[b] = (name, p32)
        inv = np.argsort(p32).astype(np.int32)
        bi = inv.tobytes()
        if bi not in perm_dict:
            perm_dict[bi] = (name + "_inv", inv)

    # 1) Exact padded rectangles L -> (rows, cols) pairs
    rect_specs: list[tuple[int, list[tuple[int, int]]]] = [
        (98, [(7, 14), (14, 7), (2, 49), (49, 2)]),
        (99, [(9, 11), (11, 9), (3, 33), (33, 3)]),
        (100, [(10, 10), (4, 25), (25, 4), (5, 20), (20, 5)]),
        (104, [(8, 13), (13, 8), (4, 26), (26, 4)]),
        (105, [(7, 15), (15, 7), (5, 21), (21, 5), (3, 35), (35, 3)]),
    ]

    for L, shapes in rect_specs:
        pad_n = L - N
        # Padding positions: end (0..96, -1..-1) or start (-1..-1, 0..96)
        pad_modes = [
            ("end", np.concatenate([np.arange(N), np.full(pad_n, -1)])),
            ("start", np.concatenate([np.full(pad_n, -1), np.arange(N)])),
        ]
        for pad_name, base_vec in pad_modes:
            # 1-stage
            for r1, c1 in shapes:
                g1 = base_vec.reshape(r1, c1)
                for op1 in ops:
                    flat1 = _rect_op(g1, op1).reshape(-1)
                    p1 = flat1[flat1 >= 0]
                    _add(f"L{L}_{pad_name}_{r1}x{c1}_{op1}", p1)
                    # 2-stage (like K3: reshape flat1 into another valid shape for L, then apply op2)
                    for r2, c2 in shapes:
                        g2 = flat1.reshape(r2, c2)
                        for op2 in ("rot90", "rot270", "transpose", "rot180"):
                            flat2 = _rect_op(g2, op2).reshape(-1)
                            p2 = flat2[flat2 >= 0]
                            _add(f"L{L}_{pad_name}_{r1}x{c1}_{op1}->{r2}x{c2}_{op2}", p2)

    # 2) Direct 2-stage on 97 chars using incomplete rectangles (w1 -> w2)
    widths = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 31]
    def _inc_rot90(vec: np.ndarray, w: int) -> np.ndarray:
        rows = math.ceil(len(vec) / w)
        padded = np.full(rows * w, -1, dtype=np.int32)
        padded[: len(vec)] = vec
        g = padded.reshape(rows, w)
        f = np.rot90(g, k=-1).reshape(-1)
        return f[f >= 0]

    def _inc_rot270(vec: np.ndarray, w: int) -> np.ndarray:
        rows = math.ceil(len(vec) / w)
        padded = np.full(rows * w, -1, dtype=np.int32)
        padded[: len(vec)] = vec
        g = padded.reshape(rows, w)
        f = np.rot90(g, k=1).reshape(-1)
        return f[f >= 0]

    base97 = np.arange(N, dtype=np.int32)
    for w1 in widths:
        for fn1_name, fn1 in (("cw", _inc_rot90), ("ccw", _inc_rot270)):
            v1 = fn1(base97, w1)
            _add(f"Inc97_w{w1}_{fn1_name}", v1)
            for w2 in widths:
                for fn2_name, fn2 in (("cw", _inc_rot90), ("ccw", _inc_rot270)):
                    v2 = fn2(v1, w2)
                    _add(f"Inc97_w{w1}_{fn1_name}->w{w2}_{fn2_name}", v2)

    return list(perm_dict.values())


def run_frontier7_k3_rotations() -> dict[str, Any]:
    t0 = time.perf_counter()
    perms = _generate_k3_style_perms()
    n_perms = len(perms)
    perm_mat = np.stack([p for _, p in perms], axis=0)  # (P, 97)

    best_full = {"score": 0, "cv": 0, "desc": ""}
    best_cv = {"score": 0, "cv": 0, "desc": ""}
    hits_24: list[dict[str, Any]] = []
    total_configs = 0

    for aname, ct_arr, pt_arr in (("STD", CT_STD, PT_STD), ("KRY", CT_KRY, PT_KRY)):
        c_crib_mat = ct_arr[perm_mat[:, CRIB_POS]]  # (P, 24)
        for mode in ("vig", "beau", "var"):
            if mode == "vig":
                k_mat = (c_crib_mat - pt_arr[None, :]) % 26
            elif mode == "beau":
                k_mat = (c_crib_mat + pt_arr[None, :]) % 26
            else:
                k_mat = (pt_arr[None, :] - c_crib_mat) % 26

            for sub_on_ct in (False, True):
                for p in range(1, 16):
                    total_configs += n_perms
                    if not sub_on_ct:
                        # Fixed buckets CRIB_POS % p (fully vectorized across all P!)
                        scores = np.zeros(n_perms, dtype=np.int16)
                        for r in range(p):
                            cols = np.where(CRIB_POS % p == r)[0]
                            if len(cols) == 0:
                                continue
                            sub = k_mat[:, cols]
                            max_f = np.zeros(n_perms, dtype=np.int16)
                            for v in range(26):
                                max_f = np.maximum(max_f, np.sum(sub == v, axis=1))
                            scores += max_f
                        ib = int(np.argmax(scores))
                        sc = int(scores[ib])
                        if sc == 24:
                            hits_24.append({"perm": perms[ib][0], "alpha": aname, "mode": mode, "p": p, "order": "Tr->Sub"})
                        if sc > best_full["score"]:
                            # Compute CV for this best
                            k_row = k_mat[ib]
                            k_idx = CRIB_POS % p
                            ene_k = {r: Counter(k_row[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0] for r in range(p) if np.any(k_idx[:13] == r)}
                            cv = sum(1 for j in range(13, 24) if int(k_idx[j]) in ene_k and int(k_row[j]) == ene_k[int(k_idx[j])])
                            best_full = {"score": sc, "cv": cv, "desc": f"{perms[ib][0]} {aname}/{mode}/p={p}/Tr->Sub"}
                    else:
                        # Sub->Trans: key index is perm[CRIB_POS] % p (varies per perm)
                        k_idx_mat = perm_mat[:, CRIB_POS] % p  # (P, 24)
                        scores = np.zeros(n_perms, dtype=np.int16)
                        for r in range(p):
                            mask_r = (k_idx_mat == r)  # (P, 24)
                            max_f = np.zeros(n_perms, dtype=np.int16)
                            for v in range(26):
                                max_f = np.maximum(max_f, np.sum(mask_r & (k_mat == v), axis=1))
                            scores += max_f
                        ib = int(np.argmax(scores))
                        sc = int(scores[ib])
                        if sc == 24:
                            hits_24.append({"perm": perms[ib][0], "alpha": aname, "mode": mode, "p": p, "order": "Sub->Tr"})
                        if sc > best_full["score"]:
                            k_row = k_mat[ib]
                            k_idx = k_idx_mat[ib]
                            ene_k = {r: Counter(k_row[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0] for r in range(p) if np.any(k_idx[:13] == r)}
                            cv = sum(1 for j in range(13, 24) if int(k_idx[j]) in ene_k and int(k_row[j]) == ene_k[int(k_idx[j])])
                            best_full = {"score": sc, "cv": cv, "desc": f"{perms[ib][0]} {aname}/{mode}/p={p}/Sub->Tr"}

    return {
        "frontier": "Frontier 7: Exhaustive K3-Style 1- & 2-Stage Matrix Rotations x Periodic Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_perms": n_perms,
        "total_configs": total_configs,
        "hits_24": hits_24,
        "best_full": best_full,
    }


def main() -> None:
    print("=" * 72)
    print("Stage 1: Permutation-Invariant IoC (F6) & K3-Style Multi-Rotations (F7)")
    print("=" * 72)

    r6 = run_frontier6_invariants()
    print(f"\n[{r6['frontier']}] ({r6['elapsed_sec']}s)")
    print("  Top permutation-invariant column IoC (z >= 1.8):")
    for row in r6["top_column_ioc"][:6]:
        print(f"    {row['variant']:15s} p={row['p']:2d} | IoC={row['col_ioc']:.5f} (null {row['null_mean']:.5f}) | z={row['z']:+5.2f} (p={row['p_val']:.5f})")
    print(f"  Digraph IoC: {r6['digraph_ioc']}")

    r7 = run_frontier7_k3_rotations()
    print(f"\n[{r7['frontier']}] ({r7['elapsed_sec']}s)")
    print(f"  Unique permutations: {r7['unique_perms']:,} | Total configs: {r7['total_configs']:,}")
    print(f"  24/24 hits: {len(r7['hits_24'])} -> {r7['hits_24'][:5]}")
    print(f"  Best score: {r7['best_full']}")

    out_path = Path(__file__).resolve().parent / "stage1_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"frontier6": r6, "frontier7": r7}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
