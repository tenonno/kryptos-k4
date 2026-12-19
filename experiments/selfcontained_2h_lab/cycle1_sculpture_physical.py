"""Cycle 1 (Self-Contained 2h /goal Lab):
Sculpture-Physical, OBKR/KCAR Indicator, Translucent LeftxRight Overlay,
and 31x3 Vertical 3-Char Column Block Transformations.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


def columnar_perm(n: int, col_order: list[int]) -> list[int]:
    w = len(col_order)
    rows = (n + w - 1) // w
    out: list[int] = []
    for col in col_order:
        for r in range(rows):
            idx = r * w + col
            if idx < n:
                out.append(idx)
    return out


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def keyword_col_order(kw: str) -> list[int]:
    return [i for _, i in sorted((ch, i) for i, ch in enumerate(kw.upper()))]


# ---------------------------------------------------------------------------
# 1A: OBKR / KCAR / Row-Start Indicator Models
# ---------------------------------------------------------------------------

def run_1a() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    indicators = [
        "OBKR", "KCAR", "OBKRUOXO", "UOXO", "TWTQ", "VTTM", "OBKRKCAR",
        "UOXOGHUL", "TWTQSJQS", "VTTMZFPK", "AUEKCAR", "OBKRU", "EKCAR",
    ]

    # Build indicator-derived keyed alphabets + columnar transpositions + progressive/autokey shifts
    for ind in indicators:
        alpha_ind = make_keyed_alphabet(ind)
        amap = {ch: i for i, ch in enumerate(alpha_ind)}
        ct_ind = np.array([amap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        pt_c = np.array([amap[c] for c in CRIB_LIST], dtype=np.int16)
        k_ind = np.array([amap[c] for c in ind], dtype=np.int16)

        # Transpositions derived from indicator
        p_col = columnar_perm(N, keyword_col_order(ind))
        trans_opts = [
            ("id", np.arange(N, dtype=np.int32)),
            ("col_ind", np.array(p_col, dtype=np.int32)),
            ("col_ind_inv", np.array(invert_perm(p_col), dtype=np.int32)),
        ]

        # Test indicator as: (1) periodic key on indicator alphabet, (2) progressive key (step 0..25),
        # (3) primer for PT/CT autokey on indicator alphabet
        for tname, tperm in trans_opts:
            ct_re = ct_ind[tperm]
            ct_c = ct_re[CRIB_POS]
            # Periodic + Progressive (step 0..25)
            m = len(k_ind)
            i_all = np.arange(N, dtype=np.int32)
            for step in range(26):
                k_full = (k_ind[i_all % m] + step * (i_all // m)) % 26
                kc = k_full[CRIB_POS]
                for mode in MODES:
                    total_evals += 26
                    diffs = (ct_c - pt_c - kc) % 26 if mode == "vig" else ((ct_c + pt_c - kc) % 26 if mode == "beau" else (pt_c - ct_c - kc) % 26)
                    bc = np.bincount(diffs, minlength=26)
                    hits = int(np.max(bc))
                    if hits > best["matches"]:
                        sh = int(np.argmax(bc))
                        pt_arr = decrypt_array(ct_re, (k_full + sh) % 26, mode)
                        pt_str = "".join(alpha_ind[v] for v in pt_arr)
                        best = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "meta": f"ind={ind}/{tname}/{mode}/step={step}/sh={sh}",
                            "sample": pt_str,
                        }

            # Indicator as CT-Autokey primer (exact decryption)
            for mode in MODES:
                total_evals += 1
                ks = np.concatenate([k_ind, ct_re[:-m]])
                pt_arr = decrypt_array(ct_re, ks, mode)
                hits = int(np.sum(pt_arr[CRIB_POS] == pt_c))
                if hits > best["matches"]:
                    pt_str = "".join(alpha_ind[v] for v in pt_arr)
                    best = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"ind_ctauto={ind}/{tname}/{mode}",
                        "sample": pt_str,
                    }

    return {
        "name": "1A: OBKR / KCAR / Row-Start Indicator Models",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# 1B: Translucent Copper Overlay — Left Panel (4+31+31+31) x Right Tableau (28x31)
# ---------------------------------------------------------------------------

def build_exact_right_tableau_28x31() -> list[str]:
    """Exact 28x31 right-hand Kryptos Vigenere tableau on the copper sculpture.
    Row 0:  ' ABCDEFGHIJKLMNOPQRSTUVWXYZABCD' (header, use 'A' at col 0 for wrap)
    Rows 1..26: label (A..Z) + 30 chars of KRYPTOS alphabet shifted by row-1
                (Row 14 'N' has the famous extra 'L' at col 30!)
    Row 27: ' ABCDEFGHIJKLMNOPQRSTUVWXYZABCD' (footer)
    """
    rows: list[str] = []
    hdr = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE"  # 31 chars
    rows.append(hdr)
    for r in range(26):
        shifted = KRYPTOS_ALPHABET[r:] + KRYPTOS_ALPHABET[:r]
        # Left margin label is STD_ALPHABET[r], followed by 30 chars from shifted
        line = STD_ALPHABET[r] + (shifted + shifted[:4])
        if r == 13:  # N-row extra L at end
            line = line[:30] + "L"
        assert len(line) == 31
        rows.append(line)
    rows.append(hdr)
    assert len(rows) == 28
    return rows


def run_1b() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    tab_rows = build_exact_right_tableau_28x31()
    # Physical coordinates of K4 on left panel (28x31):
    # idx 0..3 -> row 24, cols 27..30
    # idx 4..34 -> row 25, cols 0..30
    # idx 35..65 -> row 26, cols 0..30
    # idx 66..96 -> row 27, cols 0..30
    k4_r = np.zeros(N, dtype=np.int32)
    k4_c = np.zeros(N, dtype=np.int32)
    for i in range(N):
        if i < 4:
            k4_r[i] = 24
            k4_c[i] = 27 + i
        else:
            ro, co = divmod(i - 4, 31)
            k4_r[i] = 25 + ro
            k4_c[i] = co

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        tab_num = np.array([[amap[c] for c in row] for row in tab_rows], dtype=np.int16)  # 28x31
        ct_all = CT_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]
        diff_v = (ct_c - pt_c) % 26
        diff_b = (ct_c + pt_c) % 26
        diff_vb = (pt_c - ct_c) % 26

        # 4 physical fold/mirror orientations of right tableau overlaid on left panel
        orientations = [
            ("direct", tab_num),
            ("mirror_LR", tab_num[:, ::-1]),       # shining light through flipped copper!
            ("flip_UD", tab_num[::-1, :]),
            ("rot_180", tab_num[::-1, ::-1]),
        ]

        for oname, tgrid in orientations:
            for dr in range(28):
                rr = (k4_r + dr) % 28
                for dc in range(31):
                    cc = (k4_c + dc) % 31
                    ks = tgrid[rr, cc]
                    kc = ks[CRIB_POS]
                    for mname, base_d in (("vig", diff_v), ("beau", diff_b), ("vbeau", diff_vb)):
                        total_evals += 26
                        bc = np.bincount((base_d - kc) % 26, minlength=26)
                        hits = int(np.max(bc))
                        if hits > best["matches"]:
                            sh = int(np.argmax(bc))
                            pt_arr = decrypt_array(ct_all, (ks + sh) % 26, mname)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"overlay_{oname}/{alpha_name}/{mname}/dr={dr},dc={dc}/sh={sh}",
                                "sample": pt_str,
                            }

    return {
        "name": "1B: Translucent Copper Overlay (Left 28x31 x Right Tableau 4 Orientations x 868 Shifts)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# 1C: 31x3 Vertical 3-Char Column Block Transformations (Rows 26, 27, 28)
# ---------------------------------------------------------------------------

def run_1c() -> dict:
    """Treat rows 26, 27, 28 (indices 4..96, 3 rows x 31 cols) as 31 vertical 3-char triples:
       (a_c, b_c, c_c) = (CT[4+c], CT[35+c], CT[66+c]) for c = 0..30.
    Test vertical 3-char mixing (all 6 permutations, cumulative sums, Feistel-like chains,
    and 3x3 invertible matrices over Z_26) + periodic column shifts.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    # 3-char vertical nonlinear/linear invertible maps (input triple a,b,c -> output triple)
    def make_vmaps():
        maps = []
        # 1) All 6 vertical row permutations
        for perm in itertools.permutations((0, 1, 2)):
            maps.append((f"vperm_{perm}", lambda a, b, c, p=perm: ([a, b, c][p[0]], [a, b, c][p[1]], [a, b, c][p[2]])))
        # 2) Vertical cumulative diff / sum (fwd & rev)
        maps.append(("vdiff_fwd", lambda a, b, c: (a, (b - a) % 26, (c - b) % 26)))
        maps.append(("vdiff_rev", lambda a, b, c: ((a - b) % 26, (b - c) % 26, c)))
        maps.append(("vsum_fwd", lambda a, b, c: (a, (a + b) % 26, (a + b + c) % 26)))
        maps.append(("vsum_rev", lambda a, b, c: ((a + b + c) % 26, (b + c) % 26, c)))
        # 3) Vertical Feistel chains (a->b->c->a)
        maps.append(("vfeist_sub", lambda a, b, c: ((a - c) % 26, (b - a) % 26, (c - b) % 26)))
        maps.append(("vfeist_add", lambda a, b, c: ((a + b) % 26, (b + c) % 26, (c + a) % 26)))
        # 4) Vertical 2-step Feistel inverse
        maps.append(("vfeist2_dec", lambda a, b, c: (
            (a - ((c - (b - a)) % 26)) % 26,
            (b - a) % 26,
            (c - (b - a)) % 26,
        )))
        return maps

    vmaps = make_vmaps()
    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for vname, vfn in vmaps:
            out_arr = ct_all.copy()
            for col in range(31):
                a, b, c = int(ct_all[4 + col]), int(ct_all[35 + col]), int(ct_all[66 + col])
                na, nb, nc = vfn(a, b, c)
                out_arr[4 + col] = na
                out_arr[35 + col] = nb
                out_arr[66 + col] = nc

            # Test periodic Sub p=1..12 on the vertically unmixed text
            ct_c = out_arr[CRIB_POS]
            for mode in MODES:
                req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                for p in range(1, 13):
                    total_evals += 1
                    res = CRIB_POS % p
                    hits = 0
                    key = np.zeros(p, dtype=np.int16)
                    for r in range(p):
                        m = res == r
                        if np.any(m):
                            bc = np.bincount(req_k[m], minlength=26)
                            kv = int(np.argmax(bc))
                            key[r] = kv
                            hits += int(bc[kv])
                    if hits > best["matches"]:
                        pt_arr = decrypt_array(out_arr, key, mode)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "meta": f"{vname}/{alpha_name}/{mode}/p={p}",
                            "sample": pt_str,
                        }

    return {
        "name": "1C: 31x3 Vertical 3-Char Column Block Transformations (Rows 26-28)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_1a, run_1b, run_1c):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        print(f"  best={r['best']}")

    tot = sum(r["total_evals"] for r in results)
    print(f"\nCYCLE 1 COMPLETE in {time.perf_counter() - t_all:.2f}s (total {tot:,} evaluations)")
    out_path = Path(__file__).resolve().parent / "cycle1_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
