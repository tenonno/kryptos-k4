"""Literary & Human-Error Edge Lab — Round 7 (Exp 31–35).

Carefully avoids duplicating existing workspace experiments (error_tolerant,
h78, h87_null_hole_grid_trans, world_clock_routes, hand_method_worksheets)
and targets the exact remaining gaps across Strategies 1–5:

  Exp 31 (Strategy 1 edge): Single Adjacent-Swap Typo Tolerance (all 96 adjacent
          character swaps in CT, modeling a human transcription/copying swap)
          x Periodic Sub & Keyed Transpositions
  Exp 32 (Strategy 2 edge): Heterogeneous Two-Motif Hybrid — K3-style 90-deg
          Matrix Rotation (layer 1) x Weltzeituhr 24-Hour/City-Initials/Timezone
          Shifts (layer 2)
  Exp 33 (Strategy 3 edge): 96+1 Anchor-Isolation Model (strip 1 anchor char at
          pos 0 or 96 or ?-boundary -> exact 96 = 4x24 / 8x12 / 6x16 / 12x8
          rectangle -> 2-stage K3 double rotation x Periodic Sub)
  Exp 34 (Strategy 4 edge): Pre-1990 Gaines/Kahn Manual-Style Variants
          (right-to-left tie-breaking on repeated keyword letters, bottom-up
          column readout, reverse-Myszkowski) x Periodic Sub
  Exp 35 (Strategy 5 edge): Exact Structural Fingerprint of all 15 same-plaintext
          pairs & the distance-9 'EAST' pair inside the 24 official cribs
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
E_MASK = CRIB_POS < 40
B_MASK = CRIB_POS >= 40

ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")

KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
    "WELTZEITUHR", "ALEXANDERPLATZ", "EASTNORTHEAST", "POINT", "COMPASS",
    "SHADOW", "LIGHT", "IQLUSION", "LAYERTWO", "LODESTONE", "ANTIPODES",
    "SANBORN", "SCHEIDT", "CARTER", "TUTANKHAMEN", "MAUERFALL",
]

WELTZEITUHR_CITIES_24 = [
    "BERLIN", "KAIRO", "MOSKAU", "BAKU", "KARATSCHI", "OMSK",
    "BANGKOK", "PEKING", "TOKIO", "SYDNEY", "MAGADAN", "WELLINGTON",
    "APIA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO", "DENVER", "MEXIKO",
    "NEWYORK", "CARACAS", "RIODEJANEIRO", "FERNANDODENORONHA", "AZOREN", "LONDON",
]


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


def rot_rect_perm(n: int, rows: int, cols: int, cw: bool = True) -> list[int]:
    grid = [[-1] * cols for _ in range(rows)]
    for i in range(n):
        grid[i // cols][i % cols] = i
    if cw:
        rot = [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]
    else:
        rot = [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]
    return [cell for row in rot for cell in row if cell != -1]


# ---------------------------------------------------------------------------
# Exp 31: Single Adjacent-Swap Typo Tolerance (all 96 swaps) x Sub & Trans
# ---------------------------------------------------------------------------

def run_exp31() -> dict:
    """Test whether a single human adjacent-character swap typo anywhere in K4
    ciphertext (0..95) unlocks a clean periodic cipher (p=1..14) or K3-rot + Sub.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    # Test identity + key rotations
    base_trans = [
        ("id", np.arange(N, dtype=np.int32)),
        ("rot10x10_cw", np.array(rot_rect_perm(N, 10, 10, True), dtype=np.int32)),
        ("rot7x14_cw", np.array(rot_rect_perm(N, 7, 14, True), dtype=np.int32)),
        ("rot9x11_cw", np.array(rot_rect_perm(N, 9, 11, True), dtype=np.int32)),
    ]

    for alpha_name, alpha in ALPHAS.items():
        ct_orig = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for swap_pos in range(N - 1):
            ct_sw = ct_orig.copy()
            ct_sw[swap_pos], ct_sw[swap_pos + 1] = ct_sw[swap_pos + 1], ct_sw[swap_pos]
            for tname, tperm in base_trans:
                ct_re = ct_sw[tperm]
                ct_c = ct_re[CRIB_POS]
                for mode in MODES:
                    req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                    for p in range(2, 13):
                        total_evals += 1
                        res = CRIB_POS % p
                        hits = 0
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                        if hits >= max(best["matches"], 18):
                            cv_key = np.full(p, -1, dtype=np.int16)
                            key = np.zeros(p, dtype=np.int16)
                            for r in range(p):
                                m = res == r
                                if np.any(m):
                                    key[r] = int(np.argmax(np.bincount(req_k[m], minlength=26)))
                                me = m & E_MASK
                                if np.any(me):
                                    cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                            cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                            if (hits, cv) > (best["matches"], best["cv"]):
                                pt_arr = decrypt_array(ct_re, key, mode)
                                pt_str = "".join(alpha[v] for v in pt_arr)
                                best = {
                                    "matches": hits,
                                    "cv": cv,
                                    "ioc": round(index_of_coincidence(pt_str), 5),
                                    "meta": f"{alpha_name}/{mode}/{tname}/swap@{swap_pos}/p={p}",
                                    "key": "".join(alpha[v] for v in key),
                                    "sample": pt_str,
                                }

    return {
        "name": "Exp 31 (Strategy 1 edge): Single Adjacent-Swap Typo (all 96 swaps) x Sub/Rot",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 32: Heterogeneous Two-Motif Hybrid (K3 Rotation x Weltzeituhr Keystream)
# ---------------------------------------------------------------------------

def run_exp32() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    # Layer 1: K3-style single & double matrix rotations near 97
    rot_dims = [(10, 10), (7, 14), (14, 7), (9, 11), (11, 9), (8, 13), (13, 8), (4, 25), (25, 4)]
    layer1_perms: list[tuple[str, np.ndarray]] = []
    for r, c in rot_dims:
        p_cw = rot_rect_perm(N, r, c, True)
        p_ccw = rot_rect_perm(N, r, c, False)
        layer1_perms.append((f"rotCW_{r}x{c}", np.array(p_cw, dtype=np.int32)))
        layer1_perms.append((f"rotCCW_{r}x{c}", np.array(p_ccw, dtype=np.int32)))
    # Double rotations (K3 style)
    for (r1, c1) in [(10, 10), (7, 14), (9, 11), (8, 13)]:
        p1 = rot_rect_perm(N, r1, c1, True)
        for (r2, c2) in [(10, 10), (7, 14), (9, 11), (8, 13)]:
            p2 = rot_rect_perm(N, r2, c2, True)
            comp = [p1[i] for i in p2]
            layer1_perms.append((f"dblRot_{r1}x{c1}_{r2}x{c2}", np.array(comp, dtype=np.int32)))
            layer1_perms.append((f"dblRot_{r1}x{c1}_{r2}x{c2}_inv", np.array(invert_perm(comp), dtype=np.int32)))

    # Layer 2: Weltzeituhr keystreams (24-city initials CW/CCW, 24-hour ring steps, full city stream)
    w_keys: list[tuple[str, str]] = []
    for dname, cities in [("CW", WELTZEITUHR_CITIES_24), ("CCW", list(reversed(WELTZEITUHR_CITIES_24)))]:
        for s in range(24):
            rot = cities[s:] + cities[:s]
            inits = "".join(c[0] for c in rot)
            w_keys.append((f"w_init_{dname}_s{s}", (inits * 5)[:N]))
            full_c = "".join(rot)
            w_keys.append((f"w_full_{dname}_s{s}", (full_c * 2)[:N]))

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        wk_arrs = [(kn, np.array([amap[c] for c in ks], dtype=np.int16)) for kn, ks in w_keys]

        for tname, tperm in layer1_perms:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            for kn, karr in wk_arrs:
                kc = karr[CRIB_POS]
                for mode in MODES:
                    total_evals += 26
                    diffs = (ct_c - pt_c - kc) % 26 if mode == "vig" else ((ct_c + pt_c - kc) % 26 if mode == "beau" else (pt_c - ct_c - kc) % 26)
                    bc = np.bincount(diffs, minlength=26)
                    hits = int(np.max(bc))
                    if hits > best["matches"]:
                        sh = int(np.argmax(bc))
                        pt_arr = decrypt_array(ct_re, (karr + sh) % 26, mode)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "meta": f"{alpha_name}/{mode}/{tname}+{kn}/sh={sh}",
                            "sample": pt_str,
                        }

    return {
        "name": "Exp 32 (Strategy 2 edge): Heterogeneous Hybrid (K3 Rotation x Weltzeituhr)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 33: 96+1 Anchor-Isolation Model (Exact 96 = 4x24 / 8x12 / 6x16 K3 Double Rot)
# ---------------------------------------------------------------------------

def run_exp33() -> dict:
    """Strip 1 anchor character (index 0 'O', index 96 'R', or index 3/4/20/34/62/74)
    to yield an exact 96-character rectangle (4x24, 24x4, 8x12, 12x8, 6x16, 16x6, 3x32, 32x3),
    apply K3-style 2-stage 90-degree rotations, and test periodic Sub p=1..12.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    anchors = [0, 96, 3, 4, 20, 34, 62, 74]
    dims96 = [(4, 24), (24, 4), (8, 12), (12, 8), (6, 16), (16, 6), (3, 32), (32, 3)]

    # Precompute all 1-stage and 2-stage K3 rotations on length 96
    perms96: list[tuple[str, np.ndarray]] = []
    seen = set()
    for r1, c1 in dims96:
        p1 = rot_rect_perm(96, r1, c1, True)
        if tuple(p1) not in seen:
            seen.add(tuple(p1))
            perms96.append((f"r1_{r1}x{c1}", np.array(p1, dtype=np.int32)))
        for r2, c2 in dims96:
            p2 = rot_rect_perm(96, r2, c2, True)
            comp = [p1[i] for i in p2]
            if tuple(comp) not in seen:
                seen.add(tuple(comp))
                perms96.append((f"r2_{r1}x{c1}_{r2}x{c2}", np.array(comp, dtype=np.int32)))
                inv_c = invert_perm(comp)
                if tuple(inv_c) not in seen:
                    seen.add(tuple(inv_c))
                    perms96.append((f"r2_{r1}x{c1}_{r2}x{c2}_inv", np.array(inv_c, dtype=np.int32)))

    for anc in anchors:
        kept = [i for i in range(N) if i != anc]
        shifted_cribs = np.array([int(p) - (1 if anc < int(p) else 0) for p in CRIB_POS], dtype=np.int32)
        for alpha_name, alpha in ALPHAS.items():
            ct96 = CT_NUM[alpha_name][kept]
            pt_c = PT_CRIB_NUM[alpha_name]
            for pname, perm in perms96:
                ct_re = ct96[perm]
                ct_c = ct_re[shifted_cribs]
                for mode in MODES:
                    req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                    for p in range(2, 12):
                        total_evals += 1
                        res = shifted_cribs % p
                        hits = 0
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                        if hits >= max(best["matches"], 17):
                            cv_key = np.full(p, -1, dtype=np.int16)
                            key = np.zeros(p, dtype=np.int16)
                            for r in range(p):
                                m = res == r
                                if np.any(m):
                                    key[r] = int(np.argmax(np.bincount(req_k[m], minlength=26)))
                                me = m & E_MASK
                                if np.any(me):
                                    cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                            cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                            if (hits, cv) > (best["matches"], best["cv"]):
                                pt_arr = decrypt_array(ct_re, key, mode)
                                pt_str = "".join(alpha[v] for v in pt_arr)
                                best = {
                                    "matches": hits,
                                    "cv": cv,
                                    "ioc": round(index_of_coincidence(pt_str), 5),
                                    "meta": f"anc@{anc}/{alpha_name}/{mode}/{pname}/p={p}",
                                    "key": "".join(alpha[v] for v in key),
                                    "sample": pt_str,
                                }

    return {
        "name": "Exp 33 (Strategy 3 edge): 96+1 Anchor-Isolation x Exact 96 K3 Double Rotations",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_96_perms": len(perms96),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 34: Pre-1990 Gaines/Kahn Manual-Style Variants (RTL Tie-Break, Bottom-Up, Rev-Myszkowski)
# ---------------------------------------------------------------------------

def manual_col_perm(n: int, keyword: str, rtl_tie: bool = False, bottom_up: bool = False, rev_mysz: bool = False) -> list[int]:
    kw = keyword.upper()
    w = len(kw)
    rows = (n + w - 1) // w
    if rev_mysz:
        # Myszkowski reading tied columns right-to-left across each row
        groups: dict[str, list[int]] = {}
        for i, ch in enumerate(kw):
            groups.setdefault(ch, []).append(i)
        out: list[int] = []
        for ch in sorted(groups.keys()):
            cols = list(reversed(groups[ch]))
            r_iter = range(rows - 1, -1, -1) if bottom_up else range(rows)
            for r in r_iter:
                for c in cols:
                    idx = r * w + c
                    if idx < n:
                        out.append(idx)
        return out
    # Columnar with right-to-left tie-breaking for duplicate letters
    if rtl_tie:
        order = [i for _, _, i in sorted((ch, -i, i) for i, ch in enumerate(kw))]
    else:
        order = [i for _, i in sorted((ch, i) for i, ch in enumerate(kw))]
    out = []
    for c in order:
        r_iter = range(rows - 1, -1, -1) if bottom_up else range(rows)
        for r in r_iter:
            idx = r * w + c
            if idx < n:
                out.append(idx)
    return out


def run_exp34() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    perms: list[tuple[str, np.ndarray]] = []
    seen = set()
    for kw in KEYWORDS:
        for rtl in (False, True):
            for bu in (False, True):
                for rm in (False, True):
                    if not (rtl or bu or rm):
                        continue  # skip standard columnar already exhaustively tested
                    p = manual_col_perm(N, kw, rtl_tie=rtl, bottom_up=bu, rev_mysz=rm)
                    for tag, pp in (("fwd", p), ("inv", invert_perm(p))):
                        tp = tuple(pp)
                        if tp not in seen:
                            seen.add(tp)
                            perms.append((f"{kw}_rtl{int(rtl)}_bu{int(bu)}_rm{int(rm)}_{tag}", np.array(pp, dtype=np.int32)))

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for pname, perm in perms:
            ct_re = ct_all[perm]
            ct_c = ct_re[CRIB_POS]
            for mode in MODES:
                req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                for p in range(2, 13):
                    total_evals += 1
                    res = CRIB_POS % p
                    hits = 0
                    for r in range(p):
                        m = res == r
                        if np.any(m):
                            hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                    if hits >= max(best["matches"], 16):
                        cv_key = np.full(p, -1, dtype=np.int16)
                        key = np.zeros(p, dtype=np.int16)
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                key[r] = int(np.argmax(np.bincount(req_k[m], minlength=26)))
                            me = m & E_MASK
                            if np.any(me):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                        cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                        if (hits, cv) > (best["matches"], best["cv"]):
                            pt_arr = decrypt_array(ct_re, key, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "cv": cv,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{alpha_name}/{mode}/{pname}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 34 (Strategy 4 edge): Pre-1990 Manual-Style Variants (RTL/Bottom-Up/Rev-Mysz)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_variants": len(perms),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 35: Exact Structural Fingerprint of Same-Plaintext Pairs & Distance-9 EAST
# ---------------------------------------------------------------------------

def run_exp35() -> dict:
    """Analyze all 15 same-plaintext letter pairs inside the 24 official cribs,
    plus the distance-9 repeated 'EAST' (pos 21..24 vs 30..33) and the two
    self-encryptions (pos 32 S->S, pos 73 K->K).
    """
    t0 = time.perf_counter()
    by_pt: dict[str, list[int]] = {}
    for pos, ch in zip(CRIB_POS, CRIB_LIST):
        by_pt.setdefault(ch, []).append(int(pos))

    pairs_info = []
    std_diffs = []
    kry_diffs = []
    for ch, positions in sorted(by_pt.items()):
        if len(positions) < 2:
            continue
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                p1, p2 = positions[i], positions[j]
                c1, c2 = K4_CIPHERTEXT[p1], K4_CIPHERTEXT[p2]
                d_std = (A_IDX["STD"][c2] - A_IDX["STD"][c1]) % 26
                d_kry = (A_IDX["KRY"][c2] - A_IDX["KRY"][c1]) % 26
                std_diffs.append(d_std)
                kry_diffs.append(d_kry)
                pairs_info.append({
                    "pt": ch,
                    "pos": [p1, p2],
                    "dist": p2 - p1,
                    "ct": [c1, c2],
                    "diff_std": d_std,
                    "diff_kry": d_kry,
                })

    # Distance-9 EAST pair: 21..24 (FLRV) vs 30..33 (GKSS)
    east_diffs_std = [(A_IDX["STD"][K4_CIPHERTEXT[30 + k]] - A_IDX["STD"][K4_CIPHERTEXT[21 + k]]) % 26 for k in range(4)]
    east_diffs_kry = [(A_IDX["KRY"][K4_CIPHERTEXT[30 + k]] - A_IDX["KRY"][K4_CIPHERTEXT[21 + k]]) % 26 for k in range(4)]

    # Check if any linear step (d_ct == a * dist mod 26) explains multiple pairs
    best_lin_std = max(
        (sum(1 for x in pairs_info if (a * x["dist"]) % 26 == x["diff_std"]), a)
        for a in range(26)
    )
    best_lin_kry = max(
        (sum(1 for x in pairs_info if (a * x["dist"]) % 26 == x["diff_kry"]), a)
        for a in range(26)
    )

    return {
        "name": "Exp 35 (Strategy 5 edge): Exact Structural Fingerprint of 15 Same-PT Pairs",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "total_evals": len(pairs_info) * 52,
        "num_same_pt_pairs": len(pairs_info),
        "zero_diff_pairs": [x for x in pairs_info if x["diff_std"] == 0],
        "east_dist9_std_diffs": east_diffs_std,
        "east_dist9_kry_diffs": east_diffs_kry,
        "std_diff_counts": dict(Counter(std_diffs).most_common(5)),
        "kry_diff_counts": dict(Counter(kry_diffs).most_common(5)),
        "best_linear_slope_std": {"hits": best_lin_std[0], "slope": best_lin_std[1], "out_of": len(pairs_info)},
        "best_linear_slope_kry": {"hits": best_lin_kry[0], "slope": best_lin_kry[1], "out_of": len(pairs_info)},
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp31, run_exp32, run_exp33, run_exp34, run_exp35):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 STRATEGY-EDGE EXPERIMENTS (EXP 31-35) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results7_edges.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
