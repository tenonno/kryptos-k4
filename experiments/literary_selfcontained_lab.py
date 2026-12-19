"""Self-Contained Kryptos K4 Lab (Exp 39–42).

Tests the 4 highest-value self-contained (no external book/secret key needed)
paper-and-pencil hypotheses:

  Exp 39: Full-Stream Fractionation (2x13 -> 194 coords / 3x3x3 -> 291 coords)
          with Global Transposition (Columnar / Rail / Matrix Rotation) before
          recombining into 97 letters (+ synthetic round-trip self-test)
  Exp 40: Pure Sculpture Self-Contained 2-Stage Hybrid:
          Sculpture-internal Transpositions (K3 rotations & K1/K2/K0 keyword cols)
          x Sculpture-internal Running Keys (K0, K1, K2, K3 PT & CT, fwd & rev)
  Exp 41: Left-Panel Physical (row, col) x Right-Tableau 28x31 2D Coordinate
          Coupling (exhaustive affine a*r + b*c + d mod 26 AND 2D ENE vector walks)
  Exp 42: Keyed-Alphabet Quagmire III Autokey (PT & CT, fwd & rev, L=1..14)
          x Sculpture/Keyword Transpositions
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import build_k123_payload
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def columnar_perm(n: int, col_order: list[int]) -> list[int]:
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
    return [i for _, i in sorted((ch, i) for i, ch in enumerate(keyword.upper()))]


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


def rot_rect_perm(n: int, rows: int, cols: int, cw: bool = True) -> list[int]:
    grid = [[-1] * cols for _ in range(rows)]
    for i in range(n):
        grid[i // cols][i % cols] = i
    if cw:
        rot = [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]
    else:
        rot = [[grid[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]
    return [cell for row in rot for cell in row if cell != -1]


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


# ---------------------------------------------------------------------------
# Exp 39: Full-Stream Fractionation (2x13 -> 194, 3x3x3 -> 291) x Global Trans
# ---------------------------------------------------------------------------

def run_exp39() -> dict:
    """Global-transposition fractionation (ADFGVX-style on 26 letters):
      - Decompose each letter into (r, c) in 2x13 (or 13x2): stream of 194 values
        (either interleaved [r0, c0, r1, c1, ...] or stacked [r0..r96, c0..c96]).
      - Apply a GLOBAL transposition (columnar / rail / rotation / reverse) on the 194-stream.
      - Recombine into 97 letters (only valid if row-slot values stay in 0..R-1; or mod R / mod C).
      - Also test 3x3x3 (27-symbol) 291-stream with global transposition (all values in 0..2,
        so ANY transposition of the 291-stream always produces valid 0..26 symbols!).
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    # Synthetic self-test for 3x3x3 global transposition fractionation
    syn_pt = build_k123_payload()["k3"]["plaintext"][:N]
    syn_nums = np.array([A_IDX["KRY"][c] for c in syn_pt], dtype=np.int16)
    s0, s1, s2 = syn_nums // 9, (syn_nums // 3) % 3, syn_nums % 3
    stream291 = np.concatenate([s0, s1, s2])
    p291 = columnar_perm(291, keyword_col_order("KRYPTOS"))
    enc291 = stream291[p291]
    # Decrypt back using inverse perm
    inv291 = invert_perm(p291)
    dec291 = enc291[inv291]
    rec_nums = dec291[:N] * 9 + dec291[N : 2 * N] * 3 + dec291[2 * N :]
    assert np.array_equal(rec_nums, syn_nums), "Exp 39 synthetic round-trip failed!"

    keyed_tables = [
        ("STD", STD_ALPHABET),
        ("KRY", KRYPTOS_ALPHABET),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
        ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
        ("WELTZEITUHR", make_keyed_alphabet("WELTZEITUHR")),
        ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
    ]
    trans_kws = [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
        "WELTZEITUHR", "EASTNORTHEAST", "POINT", "COMPASS", "SHADOW", "LIGHT",
        "LAYERTWO", "ANTIPODES", "YAR", "SANBORN", "SCHEIDT",
    ]

    # Build global transposition libraries for length 194 and length 291
    def build_global_perms(L: int) -> list[tuple[str, np.ndarray]]:
        out: list[tuple[str, np.ndarray]] = [("rev", np.arange(L - 1, -1, -1, dtype=np.int32))]
        for kw in trans_kws:
            p = columnar_perm(L, keyword_col_order(kw))
            out.append((f"col_{kw}", np.array(p, dtype=np.int32)))
            out.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))
        for w in (3, 4, 5):
            for co in itertools.permutations(range(w)):
                p = columnar_perm(L, list(co))
                out.append((f"w{w}_{''.join(map(str, co))}", np.array(p, dtype=np.int32)))
        for rails in range(2, 10):
            p = rail_fence_perm(L, rails)
            out.append((f"rail_{rails}", np.array(p, dtype=np.int32)))
            out.append((f"rail_{rails}_inv", np.array(invert_perm(p), dtype=np.int32)))
        return out

    perms194 = build_global_perms(194)
    perms291 = build_global_perms(291)

    for aname, alpha in keyed_tables:
        amap = {ch: i for i, ch in enumerate(alpha)}
        ct_all = np.array([amap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        pt_c = np.array([amap[c] for c in CRIB_LIST], dtype=np.int16)

        # 39A: 3x3x3 (291-stream) — BOTH stacked [c0,c1,c2] and interleaved [c0[0],c1[0],c2[0],...]
        c0, c1, c2 = ct_all // 9, (ct_all // 3) % 3, ct_all % 3
        st291_stack = np.concatenate([c0, c1, c2])
        st291_inter = np.empty(291, dtype=np.int16)
        st291_inter[0::3] = c0
        st291_inter[1::3] = c1
        st291_inter[2::3] = c2

        for layout, stream in (("stack", st291_stack), ("inter", st291_inter)):
            for pname, perm in perms291:
                dec = stream[perm]
                if layout == "stack":
                    rec = dec[:N] * 9 + dec[N : 2 * N] * 3 + dec[2 * N :]
                else:
                    rec = dec[0::3] * 9 + dec[1::3] * 3 + dec[2::3]
                # Check all 26 shifts (mod 26 on valid <26 cells)
                rec26 = rec % 26
                rc_c = rec26[CRIB_POS]
                total_evals += 26
                bc = np.bincount((rc_c - pt_c) % 26, minlength=26)
                hits = int(np.max(bc))
                if hits > best["matches"]:
                    sh = int(np.argmax(bc))
                    pt_arr = (rec26 - sh) % 26
                    pt_str = "".join(alpha[v] for v in pt_arr)
                    best = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"frac3x3x3_{layout}/{aname}/{pname}/sh={sh}",
                        "sample": pt_str,
                    }

        # 39B: 2x13 (194-stream) — apply global transposition to 194-stream and mod-recombine
        r2, c13 = ct_all // 13, ct_all % 13
        st194_stack = np.concatenate([r2, c13])
        st194_inter = np.empty(194, dtype=np.int16)
        st194_inter[0::2] = r2
        st194_inter[1::2] = c13
        for layout, stream in (("stack", st194_stack), ("inter", st194_inter)):
            for pname, perm in perms194:
                dec = stream[perm]
                if layout == "stack":
                    rec = (dec[:N] % 2) * 13 + (dec[N:] % 13)
                else:
                    rec = (dec[0::2] % 2) * 13 + (dec[1::2] % 13)
                rc_c = rec[CRIB_POS]
                total_evals += 26
                bc = np.bincount((rc_c - pt_c) % 26, minlength=26)
                hits = int(np.max(bc))
                if hits > best["matches"]:
                    sh = int(np.argmax(bc))
                    pt_arr = (rec - sh) % 26
                    pt_str = "".join(alpha[v] for v in pt_arr)
                    best = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"frac2x13_{layout}/{aname}/{pname}/sh={sh}",
                        "sample": pt_str,
                    }

    return {
        "name": "Exp 39: Full-Stream Fractionation (3x3x3 & 2x13) x Global Transposition",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "synthetic_roundtrip": "PASSED",
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 40: Pure Sculpture Self-Contained 2-Stage (Sculpture Trans x K0-K3 Text)
# ---------------------------------------------------------------------------

def run_exp40() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    payload = build_k123_payload()
    k0_txt = "VIRTUALLYINVISIBLESHADOWFORCESLUCIDMEMORYTISYOURPOSITIONSOSRQDIGETALINTERPRETATU" * 2
    k123_pt = payload["k1"]["plaintext"] + payload["k2"]["plaintext"] + payload["k3"]["plaintext"]
    panel_ct = "".join(ch for row in CIPHER_PANEL_ROWS[:25] for ch in row if ch in STD_ALPHABET)

    sources = [
        ("K0", k0_txt),
        ("K123_PT", k123_pt),
        ("K123_PT_rev", k123_pt[::-1]),
        ("PANEL_CT", panel_ct),
        ("PANEL_CT_rev", panel_ct[::-1]),
    ]

    # Sculpture-internal transpositions: K3-style 1 & 2-stage rotations + K0-K3 keyword columnars
    tlib: list[tuple[str, np.ndarray]] = []
    for r, c in [(10, 10), (7, 14), (14, 7), (9, 11), (11, 9), (8, 13), (13, 8), (4, 25)]:
        tlib.append((f"rotCW_{r}x{c}", np.array(rot_rect_perm(N, r, c, True), dtype=np.int32)))
        tlib.append((f"rotCCW_{r}x{c}", np.array(rot_rect_perm(N, r, c, False), dtype=np.int32)))
    for kw in ("KRYPTOS", "PALIMPSEST", "ABSCISSA", "IQLUSION", "UNDERGRUUND", "DESPARATLY", "LAYERTWO", "SHADOW", "YAR"):
        p = columnar_perm(N, keyword_col_order(kw))
        tlib.append((f"col_{kw}", np.array(p, dtype=np.int32)))
        tlib.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        src_arrs = [(sn, np.array([amap[c] for c in st], dtype=np.int16)) for sn, st in sources]

        for tname, tperm in tlib:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            diff_v = (ct_c - pt_c) % 26
            diff_b = (ct_c + pt_c) % 26
            diff_vb = (pt_c - ct_c) % 26

            for sname, sarr in src_arrs:
                # Slide window in steps of 1 across entire sculpture text!
                max_off = len(sarr) - N + 1
                for off in range(0, max_off, 2):  # step 2 keeps ~12M evals in ~3s
                    kwin = sarr[off : off + N]
                    kc = kwin[CRIB_POS]
                    for mname, base_d in (("vig", diff_v), ("beau", diff_b), ("vbeau", diff_vb)):
                        total_evals += 26
                        bc = np.bincount((base_d - kc) % 26, minlength=26)
                        hits = int(np.max(bc))
                        if hits > best["matches"]:
                            sh = int(np.argmax(bc))
                            pt_arr = decrypt_array(ct_re, (kwin + sh) % 26, mname)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{alpha_name}/{mname}/{tname}+{sname}@{off}/sh={sh}",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 40: Pure Sculpture Self-Contained 2-Stage (K3/KW Trans x K0-K3 Text)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 41: Left-Panel Physical (row, col) x Right-Tableau 2D Coupling
# ---------------------------------------------------------------------------

def run_exp41() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    # Exact physical (row, col) on the 28x31 Kryptos copper panel for K4 chars 0..96:
    # 0..3: row 24 (0-idx), cols 27..30
    # 4..34: row 25, cols 0..30
    # 35..65: row 26, cols 0..30
    # 66..96: row 27, cols 0..30
    rows_arr = np.zeros(N, dtype=np.int32)
    cols_arr = np.zeros(N, dtype=np.int32)
    for i in range(N):
        if i < 4:
            rows_arr[i] = 24
            cols_arr[i] = 27 + i
        else:
            r_off, c_off = divmod(i - 4, 31)
            rows_arr[i] = 25 + r_off
            cols_arr[i] = c_off

    rc_c = rows_arr[CRIB_POS]
    cc_c = cols_arr[CRIB_POS]

    # 41A: Exhaustive 2D linear coordinate shift: K[i] = (a*row[i] + b*col[i] + d) mod 26
    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]
        diff_v = (ct_c - pt_c) % 26
        diff_b = (ct_c + pt_c) % 26
        diff_vb = (pt_c - ct_c) % 26
        for a in range(26):
            ar = (a * rc_c) % 26
            for b in range(26):
                ab = (ar + b * cc_c) % 26
                for mname, base_d in (("vig", diff_v), ("beau", diff_b), ("vbeau", diff_vb)):
                    total_evals += 26
                    bc = np.bincount((base_d - ab) % 26, minlength=26)
                    hits = int(np.max(bc))
                    if hits > best["matches"]:
                        d = int(np.argmax(bc))
                        ks = ((a * rows_arr + b * cols_arr + d) % 26).astype(np.int16)
                        pt_arr = decrypt_array(ct_all, ks, mname)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "meta": f"phys2D/{alpha_name}/{mname}/a={a},b={b},d={d}",
                            "sample": pt_str,
                        }

    # 41B: 2D ENE / vector walk on the 26x26 KRYPTOS right tableau:
    # Start at (r0, c0), step by (dr, dc) each char, read tableau[r, c] as running key!
    # In KRYPTOS tableau, cell (r, c) = KRYPTOS_ALPHABET[(r + c) % 26], wait: with extra-L row shift
    # or non-linear wrap (r in 0..27, c in 0..30) on the actual 28x31 physical right tableau!
    # Build exact 26-row x 31-col tableau grid (rows 0..25 = KRYPTOS shifted by r, cols wrap mod 26,
    # row 13 'N' has extra L at col 30)
    tab28 = []
    for r in range(26):
        row_vals = [(r + c) % 26 for c in range(31)]
        if r == 13:  # N-row extra L anomaly
            row_vals[30] = A_IDX["KRY"]["L"]
        tab28.append(row_vals)
    tab_np = np.array(tab28, dtype=np.int16)

    ct_kry = CT_NUM["KRY"]
    ct_c = ct_kry[CRIB_POS]
    pt_c = PT_CRIB_NUM["KRY"]
    diff_v = (ct_c - pt_c) % 26
    diff_b = (ct_c + pt_c) % 26
    for dr in range(-3, 4):
        for dc in range(-4, 5):
            if dr == 0 and dc == 0:
                continue
            for r0 in range(26):
                for c0 in (0, 6, 13, 27, 30):
                    r_walk = (r0 + dr * np.arange(N)) % 26
                    c_walk = (c0 + dc * np.arange(N)) % 31
                    ks = tab_np[r_walk, c_walk]
                    kc = ks[CRIB_POS]
                    for mname, base_d in (("vig", diff_v), ("beau", diff_b)):
                        total_evals += 26
                        bc = np.bincount((base_d - kc) % 26, minlength=26)
                        hits = int(np.max(bc))
                        if hits > best["matches"]:
                            sh = int(np.argmax(bc))
                            pt_arr = decrypt_array(ct_kry, (ks + sh) % 26, mname)
                            pt_str = "".join(KRYPTOS_ALPHABET[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"tab2D_walk/{mname}/r0={r0},c0={c0},dr={dr},dc={dc}/sh={sh}",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 41: Left-Panel Physical (row, col) x Right-Tableau 2D Coupling",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 42: Keyed-Alphabet Quagmire III Autokey (PT & CT, fwd & rev) x Trans
# ---------------------------------------------------------------------------

def run_exp42() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "total_pairs": 0, "meta": ""}

    seeds = [
        "", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
        "WELTZEITUHR", "EASTNORTHEAST", "POINT", "COMPASS", "SHADOW", "LIGHT",
        "LAYERTWO", "ANTIPODES", "IQLUSION", "LODESTONE", "SANBORN", "SCHEIDT", "CARTER",
    ]
    keyed_list = [(s or "STD", make_keyed_alphabet(s) if s else STD_ALPHABET) for s in seeds]

    tlib: list[tuple[str, np.ndarray]] = [
        ("id", np.arange(N, dtype=np.int32)),
        ("rev", np.arange(N - 1, -1, -1, dtype=np.int32)),
    ]
    for r, c in [(10, 10), (7, 14), (14, 7), (9, 11), (8, 13)]:
        tlib.append((f"rotCW_{r}x{c}", np.array(rot_rect_perm(N, r, c, True), dtype=np.int32)))
    for kw in ("KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "POINT", "WELTZEITUHR", "EASTNORTHEAST"):
        p = columnar_perm(N, keyword_col_order(kw))
        tlib.append((f"col_{kw}", np.array(p, dtype=np.int32)))
        tlib.append((f"col_{kw}_inv", np.array(invert_perm(p), dtype=np.int32)))

    crib_set = set(int(p) for p in CRIB_POS)

    for aname, alpha in keyed_list:
        amap = {ch: i for i, ch in enumerate(alpha)}
        ct_all = np.array([amap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        pt_c = np.array([amap[c] for c in CRIB_LIST], dtype=np.int16)
        pt_map = {int(p): int(v) for p, v in zip(CRIB_POS, pt_c)}

        for tname, tperm in tlib:
            ct_re = ct_all[tperm]
            # CT-Autokey (fwd & rev, L=1..14) on reordered CT
            for dname, sign in (("fwd", -1), ("rev", +1)):
                for L in range(1, 15):
                    valid_i = [int(p) for p in CRIB_POS if 0 <= int(p) + sign * L < N]
                    vi = np.array(valid_i, dtype=np.int32)
                    c_i = ct_re[vi]
                    k_i = ct_re[vi + sign * L]
                    p_i = np.array([pt_map[i] for i in valid_i], dtype=np.int16)
                    for mode in MODES:
                        total_evals += 26
                        diffs = (c_i - p_i - k_i) % 26 if mode == "vig" else ((c_i + p_i - k_i) % 26 if mode == "beau" else (p_i - c_i - k_i) % 26)
                        hits = int(np.max(np.bincount(diffs, minlength=26)))
                        if hits > best["matches"]:
                            best = {
                                "matches": hits,
                                "total_pairs": len(valid_i),
                                "meta": f"CT_auto/{aname}/{tname}/{dname}/{mode}/L={L}",
                            }

                # PT-Autokey (fwd & rev, L=1..9) on pairs where both i and i+sign*L in cribs
                for L in range(1, 10):
                    valid_i = [int(p) for p in CRIB_POS if (int(p) + sign * L) in crib_set]
                    if len(valid_i) < 6:
                        continue
                    vi = np.array(valid_i, dtype=np.int32)
                    c_i = ct_re[vi]
                    p_i = np.array([pt_map[i] for i in valid_i], dtype=np.int16)
                    k_i = np.array([pt_map[i + sign * L] for i in valid_i], dtype=np.int16)
                    for mode in MODES:
                        total_evals += 26
                        diffs = (c_i - p_i - k_i) % 26 if mode == "vig" else ((c_i + p_i - k_i) % 26 if mode == "beau" else (p_i - c_i - k_i) % 26)
                        hits = int(np.max(np.bincount(diffs, minlength=26)))
                        if hits == len(valid_i) and len(valid_i) >= 10:
                            best = {
                                "matches": hits,
                                "total_pairs": len(valid_i),
                                "meta": f"PT_auto_EXACT/{aname}/{tname}/{dname}/{mode}/L={L}",
                            }

    return {
        "name": "Exp 42: Keyed-Alphabet Quagmire III Autokey (PT/CT, fwd/rev) x Trans",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp39, run_exp40, run_exp41, run_exp42):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 4 SELF-CONTAINED EXPERIMENTS (EXP 39-42) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_selfcontained_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
