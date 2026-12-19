"""Experiment H43: K1-K3 Direct Lineage Hybrid (Quagmire III x Double 90-deg Matrix
Rotations across ALL Composite Sizes 96..108) & Compass Bearing / Magnetic Declination Shifts.

Tests two ultra-grounded, K1-K3-inspired hypotheses for Kryptos K4:

  Part A: K1/K2 x K3 Direct Lineage
    - K1 used Quagmire III (PALIMPSEST on KRYPTOS alphabet);
      K2 used Quagmire III (ABSCISSA on KRYPTOS alphabet);
      K3 used two 90-degree matrix rotations (14x24 -> rot90 -> 42x8 -> rot90).
    - Composite lengths N in {96, 98, 99, 100, 102, 104, 105, 108}:
        * N = 96: strip 1 char at start or end (all 24 cribs remain inside).
        * N > 97: pad (N - 97) chars at start or end of ciphertext, with all 3
          plaintext extraction alignments: [0:97], [pad:N], and skip-pad-cells.
    - ALL nontrivial factor pairs (r1, c1) and (r2, c2) of N, ALL 4 rotation
      direction pairs (cw/ccw x cw/ccw). (Closed under inversion!)
    - Substitution layer:
        * 18 K1-K3 / Kryptos keywords x 6 cipher variants
          ({STD, KRYPTOS} x {Vigenere/Quagmire3, Beaufort, Variant})
          in BOTH orders: Sub->Rot2 (decrypt Rot2 then Sub) and Rot2->Sub (decrypt Sub then Rot2).
        * Exact analytical upper bound over ALL 26^p periodic keys for p = 1..15
          across all 6 cipher variants and BOTH orders.

  Part B: Compass Bearing / Magnetic Declination Shifts
    - B1. Bearing & coordinate digit/number streams:
          67.5 deg (ENE), 66.51 deg (Brandenburg Gate), 70.71 deg (Weltzeituhr),
          38.9518N 77.1456W (CIA Langley decimal & K2 DMS), Berlin coords,
          1990 magnetic declination at Langley (-9.5/-10 deg) and Berlin (+0.5/+1 deg),
          and true/magnetic adjusted bearings (periodic + running-sum, with/without
          initial offset 0..25, across 6 cipher variants).
    - B2. Cumulative angular / modular rotation keystreams & quadratic magnetic drift.
    - B3. 32-point (and 16-point / 26-point) compass rose stepping, box-the-compass
          abbreviations & full-name running keys, and compass-rose grid transpositions
          (width 8, 16, 32 with coprime bearing steps + substitution).
    - B4. Declination-shifted K1/K2/Kryptos keyword polyalphabetic ciphers
          (per-char, per-period, per-row-31, and Langley/Berlin alternating shifts).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
    make_keyed_alphabet,
)

# ---------------------------------------------------------------------------
# Constants & Vectorized Helpers
# ---------------------------------------------------------------------------

N_K4 = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # shape (24,)
N_CRIBS = len(CRIB_POS)

ALPHABETS: dict[str, str] = {
    "KRYPTOS": KRYPTOS_ALPHABET,
    "STD": STD_ALPHABET,
    "PALIMPSEST": make_keyed_alphabet("PALIMPSEST"),
    "ABSCISSA": make_keyed_alphabet("ABSCISSA"),
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}

K4_NUM: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
CRIB_PT_NUM: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)
    for name in ALPHABETS
}

KEYWORDS: list[str] = [
    "PALIMPSEST",
    "ABSCISSA",
    "KRYPTOS",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "LAYERTWO",
    "MENGENLEHREUHR",
    "WELTZEITUHR",
    "SANBORN",
    "SCHEIDT",
    "SHADOW",
    "LIGHT",
    "INVISIBLE",
    "MAGNETIC",
    "IQLUSION",
    "DESPARATLY",
    "YAR",
    "HILL",
]

MODES = ("vig", "beau", "var")
COMPOSITE_SIZES = (96, 98, 99, 100, 102, 104, 105, 108)


def num_to_text(arr: np.ndarray, alpha_name: str) -> str:
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(x)] if 0 <= int(x) < 26 else "?" for x in arr)


def decrypt_num(ct: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct - key) % 26
    if mode == "beau":
        return (key - ct) % 26
    if mode == "var":
        return (ct + key) % 26
    raise ValueError(mode)


def recover_key_num(ct: np.ndarray, pt: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct - pt) % 26
    if mode == "beau":
        return (ct + pt) % 26
    if mode == "var":
        return (pt - ct) % 26
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Part A: K1/K2 x K3 Direct Lineage (Double 90-deg Matrix Rotations)
# ---------------------------------------------------------------------------

def factor_pairs(n: int) -> list[tuple[int, int]]:
    return [(r, n // r) for r in range(2, n) if n % r == 0]


def rot90_perm(rows: int, cols: int, cw: bool) -> np.ndarray:
    """Return length-(rows*cols) permutation p where out[i] = in[p[i]]."""
    grid = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    rotated = np.rot90(grid, k=-1 if cw else 1)
    return rotated.reshape(-1)


def build_double_rot_mappings() -> tuple[np.ndarray, list[str], int]:
    """Build array of shape (M, 97) where entry [m, i] is K4 index (0..96) or -1 (pad).

    Also returns human-readable labels and total raw configurations generated.
    """
    mappings: list[np.ndarray] = []
    labels: list[str] = []
    seen: set[bytes] = set()
    raw_configs = 0

    for n in COMPOSITE_SIZES:
        fpairs = factor_pairs(n)
        # Precompute single-step rot90 permutations for all factor pairs and cw/ccw
        singles: list[tuple[str, np.ndarray]] = []
        for r, c in fpairs:
            singles.append((f"{r}x{c}:CW", rot90_perm(r, c, True)))
            singles.append((f"{r}x{c}:CCW", rot90_perm(r, c, False)))

        # Build all single & double-rotation permutations:
        # step1 gives mid[j] = buf[p1[j]]; step2 gives out[i] = mid[p2[i]] = buf[p1[p2[i]]].
        rot_perms: list[tuple[str, np.ndarray]] = []
        for lbl1, p1 in singles:
            rot_perms.append((f"N={n} {lbl1}", p1))
        for lbl1, p1 in singles:
            for lbl2, p2 in singles:
                rot_perms.append((f"N={n} {lbl1}->{lbl2}", p1[p2]))

        if n == 96:
            # Strip 1 char: head (K4[1:]) or tail (K4[:96])
            for strip_side in ("strip_head", "strip_tail"):
                buf = (
                    np.arange(1, 97, dtype=np.int16)
                    if strip_side == "strip_head"
                    else np.arange(0, 96, dtype=np.int16)
                )
                for lbl, perm in rot_perms:
                    raw_configs += 1
                    out96 = buf[perm]
                    full = np.full(N_K4, -1, dtype=np.int16)
                    if strip_side == "strip_head":
                        full[1:] = out96
                    else:
                        full[:96] = out96
                    key_bytes = full.tobytes()
                    if key_bytes not in seen:
                        seen.add(key_bytes)
                        mappings.append(full)
                        labels.append(f"{lbl} [{strip_side}]")
        else:
            pad = n - N_K4
            for left_pad in range(pad + 1):
                right_pad = pad - left_pad
                pad_side = f"pad({left_pad},{right_pad})"
                buf = np.full(n, -1, dtype=np.int16)
                buf[left_pad : left_pad + N_K4] = np.arange(N_K4, dtype=np.int16)

                for lbl, perm in rot_perms:
                    out_n = buf[perm]
                    # 3 plaintext extraction alignments
                    ext_candidates = (
                        ("pt_head", out_n[:N_K4]),
                        ("pt_tail", out_n[pad:]),
                        ("skip_pad", out_n[out_n >= 0]),
                    )
                    for ext_name, cand in ext_candidates:
                        raw_configs += 1
                        key_bytes = cand.tobytes()
                        if key_bytes not in seen:
                            seen.add(key_bytes)
                            mappings.append(cand.copy())
                            labels.append(f"{lbl} [{pad_side}/{ext_name}]")

    return np.stack(mappings, axis=0), labels, raw_configs


def run_part_a() -> dict:
    t0 = time.perf_counter()
    mappings, labels, raw_rot_configs = build_double_rot_mappings()
    m_count = mappings.shape[0]
    map_crib = mappings[:, CRIB_POS]  # shape (M, 24), values in -1..96
    valid_crib = map_crib >= 0        # shape (M, 24)
    safe_map_crib = np.where(valid_crib, map_crib, 0)

    # ---- A1: 18 Keywords x 6 Variants x 2 Orders ----
    kw_tested = 0
    kw_best_score = -1
    kw_best_ioc = 0.0
    kw_best_desc = ""
    kw_best_pt = ""
    kw_top: list[tuple[int, float, str, str]] = []

    for alpha_name in ALPHABETS:
        a_idx = ALPHA_IDX[alpha_name]
        k4_arr = K4_NUM[alpha_name]
        pt_crib = CRIB_PT_NUM[alpha_name]  # shape (24,)

        # Pre-gather CT at crib positions for Order 1 (Rot2 then Sub)
        rot_ct_crib = k4_arr[safe_map_crib]  # shape (M, 24)

        for kw in KEYWORDS:
            kw_nums = np.array([a_idx[ch] for ch in kw], dtype=np.int16)
            kw_len = len(kw_nums)
            key_97 = kw_nums[np.arange(N_K4) % kw_len]
            key_crib_o1 = key_97[CRIB_POS]  # shape (24,)

            for mode in MODES:
                # Order 1: Encrypt = Sub -> Rot2; Decrypt = Rot2_inv then Sub_inv
                dec_o1 = decrypt_num(rot_ct_crib, key_crib_o1[None, :], mode)
                scores_o1 = np.sum(valid_crib & (dec_o1 == pt_crib[None, :]), axis=1)
                kw_tested += raw_rot_configs

                max_idx = int(np.argmax(scores_o1))
                sc = int(scores_o1[max_idx])
                if sc >= max(kw_best_score - 1, 7):
                    # Reconstruct full plaintext
                    row_map = mappings[max_idx]
                    valid_full = row_map >= 0
                    rot_full = np.where(valid_full, k4_arr[np.where(valid_full, row_map, 0)], -1)
                    pt_arr = np.where(valid_full, decrypt_num(rot_full, key_97, mode), -1)
                    pt_str = num_to_text(pt_arr, alpha_name)
                    ioc = index_of_coincidence(pt_str)
                    desc = f"A1-O1(Rot2->Sub) {alpha_name}/{mode} kw={kw} {labels[max_idx]}"
                    kw_top.append((sc, ioc, desc, pt_str))
                    if sc > kw_best_score or (sc == kw_best_score and ioc > kw_best_ioc):
                        kw_best_score, kw_best_ioc, kw_best_desc, kw_best_pt = sc, ioc, desc, pt_str

                # Order 2: Encrypt = Rot2 -> Sub; Decrypt = Sub_inv then Rot2_inv
                sub_k4 = decrypt_num(k4_arr, key_97, mode)
                dec_o2 = sub_k4[safe_map_crib]
                scores_o2 = np.sum(valid_crib & (dec_o2 == pt_crib[None, :]), axis=1)
                kw_tested += raw_rot_configs

                max_idx = int(np.argmax(scores_o2))
                sc = int(scores_o2[max_idx])
                if sc >= max(kw_best_score - 1, 7):
                    row_map = mappings[max_idx]
                    valid_full = row_map >= 0
                    pt_arr = np.where(valid_full, sub_k4[np.where(valid_full, row_map, 0)], -1)
                    pt_str = num_to_text(pt_arr, alpha_name)
                    ioc = index_of_coincidence(pt_str)
                    desc = f"A1-O2(Sub->Rot2) {alpha_name}/{mode} kw={kw} {labels[max_idx]}"
                    kw_top.append((sc, ioc, desc, pt_str))
                    if sc > kw_best_score or (sc == kw_best_score and ioc > kw_best_ioc):
                        kw_best_score, kw_best_ioc, kw_best_desc, kw_best_pt = sc, ioc, desc, pt_str

    # ---- A2: Exact Analytical Periodic Upper Bound p = 1..15 (Both Orders) ----
    ana_tested = 0
    ana_best_by_p: dict[int, tuple[int, str]] = {}
    ana_exact_24_hits: list[str] = []
    rows_arange = np.arange(m_count, dtype=np.int32)

    for alpha_name in ALPHABETS:
        k4_arr = K4_NUM[alpha_name]
        pt_crib = CRIB_PT_NUM[alpha_name]
        rot_ct_crib = k4_arr[safe_map_crib]  # shape (M, 24)

        for mode in MODES:
            k_req = recover_key_num(rot_ct_crib, pt_crib[None, :], mode)  # shape (M, 24)

            for p in range(1, 16):
                # Order 1: key index is CRIB_POS % p (fixed across all mappings)
                res_o1 = CRIB_POS % p
                counts_o1 = np.zeros((m_count, p, 26), dtype=np.int8)
                for j in range(N_CRIBS):
                    v = valid_crib[:, j]
                    counts_o1[rows_arange[v], res_o1[j], k_req[v, j]] += 1
                scores_o1 = counts_o1.max(axis=2).sum(axis=1)
                ana_tested += raw_rot_configs

                best_idx = int(np.argmax(scores_o1))
                sc = int(scores_o1[best_idx])
                if p not in ana_best_by_p or sc > ana_best_by_p[p][0]:
                    ana_best_by_p[p] = (sc, f"O1 {alpha_name}/{mode} {labels[best_idx]}")
                if sc == 24:
                    ana_exact_24_hits.append(f"p={p} O1 {alpha_name}/{mode} {labels[best_idx]}")

                # Order 2: key index is c_idx % p (varies per mapping)
                res_o2 = safe_map_crib % p  # shape (M, 24)
                counts_o2 = np.zeros((m_count, p, 26), dtype=np.int8)
                for j in range(N_CRIBS):
                    v = valid_crib[:, j]
                    counts_o2[rows_arange[v], res_o2[v, j], k_req[v, j]] += 1
                scores_o2 = counts_o2.max(axis=2).sum(axis=1)
                ana_tested += raw_rot_configs

                best_idx = int(np.argmax(scores_o2))
                sc = int(scores_o2[best_idx])
                if p not in ana_best_by_p or sc > ana_best_by_p[p][0]:
                    ana_best_by_p[p] = (sc, f"O2 {alpha_name}/{mode} {labels[best_idx]}")
                if sc == 24:
                    ana_exact_24_hits.append(f"p={p} O2 {alpha_name}/{mode} {labels[best_idx]}")

    kw_top.sort(key=lambda x: (-x[0], -x[1]))
    elapsed = time.perf_counter() - t0
    return {
        "unique_mappings": m_count,
        "raw_rot_configs": raw_rot_configs,
        "kw_tested": kw_tested,
        "ana_tested": ana_tested,
        "kw_best_score": kw_best_score,
        "kw_best_ioc": kw_best_ioc,
        "kw_best_desc": kw_best_desc,
        "kw_best_pt": kw_best_pt,
        "kw_top": kw_top[:5],
        "ana_best_by_p": ana_best_by_p,
        "ana_exact_24_hits": ana_exact_24_hits,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Part B: Compass Bearing / Magnetic Declination Shifts
# ---------------------------------------------------------------------------

COMPASS_32_ABBR = [
    "N", "NBE", "NNE", "NEBN", "NE", "NEBE", "ENE", "EBN",
    "E", "EBS", "ESE", "SEBE", "SE", "SEBS", "SSE", "SBE",
    "S", "SBW", "SSW", "SWBS", "SW", "SWBW", "WSW", "WBS",
    "W", "WBN", "WNW", "NWBW", "NW", "NWBN", "NNW", "NBW",
]

COMPASS_32_FULL = [
    "NORTH", "NORTHBYEAST", "NORTHNORTHEAST", "NORTHEASTBYNORTH",
    "NORTHEAST", "NORTHEASTBYEAST", "EASTNORTHEAST", "EASTBYNORTH",
    "EAST", "EASTBYSOUTH", "EASTSOUTHEAST", "SOUTHEASTBYEAST",
    "SOUTHEAST", "SOUTHEASTBYSOUTH", "SOUTHSOUTHEAST", "SOUTHBYEAST",
    "SOUTH", "SOUTHBYWEST", "SOUTHSOUTHWEST", "SOUTHWESTBYSOUTH",
    "SOUTHWEST", "SOUTHWESTBYWEST", "WESTSOUTHWEST", "WESTBYSOUTH",
    "WEST", "WESTBYNORTH", "WESTNORTHWEST", "NORTHWESTBYWEST",
    "NORTHWEST", "NORTHWESTBYNORTH", "NORTHNORTHWEST", "NORTHBYWEST",
]


def build_compass_keystreams() -> tuple[np.ndarray, list[str]]:
    """Generate a broad suite of compass/bearing/declination numeric keystreams (shape K x 97)."""
    streams: list[np.ndarray] = []
    names: list[str] = []
    idx_arr = np.arange(N_K4, dtype=np.float64)

    def add_stream(vec: np.ndarray, name: str) -> None:
        streams.append(np.mod(np.asarray(vec, dtype=np.int32), 26).astype(np.int16))
        names.append(name)

    # B1: Bearing & coordinate digit/number streams (periodic & cumulative, with offsets 0..25)
    base_seqs: list[tuple[str, list[int]]] = [
        ("ENE_67_5_digits", [6, 7, 5]),
        ("ENE_67_5_vals", [67, 5]),
        ("ENE_67_30_dms", [67, 30]),
        ("BGATE_66_51_digits", [6, 6, 5, 1]),
        ("BGATE_66_51_vals", [66, 51]),
        ("BGATE_66_30_36_dms", [66, 30, 36]),
        ("WELT_70_71_digits", [7, 0, 7, 1]),
        ("WELT_70_71_vals", [70, 71]),
        ("WELT_70_42_36_dms", [70, 42, 36]),
        ("CIA_389518_771456_digits", [3, 8, 9, 5, 1, 8, 7, 7, 1, 4, 5, 6]),
        ("CIA_389518_771456_pairs", [38, 95, 18, 77, 14, 56]),
        ("CIA_389518_digits", [3, 8, 9, 5, 1, 8]),
        ("CIA_771456_digits", [7, 7, 1, 4, 5, 6]),
        ("K2_DMS_digits", [3, 8, 5, 7, 6, 5, 7, 7, 8, 4, 4]),
        ("K2_DMS_vals", [38, 57, 6, 5, 77, 8, 44]),
        ("K2_DMS_zero_digits", [3, 8, 5, 7, 0, 6, 5, 7, 7, 0, 8, 4, 4]),
        ("BERLIN_WELT_digits", [5, 2, 5, 2, 1, 2, 1, 3, 4, 1, 3, 3]),
        ("BERLIN_BGATE_digits", [5, 2, 5, 1, 6, 3, 1, 3, 3, 7, 7, 7]),
        ("DECL_LANGLEY_95", [9, 5]),
        ("DECL_LANGLEY_10", [10]),
        ("DECL_LANGLEY_930", [9, 30]),
        ("DECL_BERLIN_05", [0, 5]),
        ("DECL_BERLIN_1", [1]),
        ("DECL_PAIR_10_1", [-10, 1]),
        ("DECL_PAIR_9_1", [-9, 1]),
        ("ENE_MAG_LANGLEY_77", [7, 7, 0]),
        ("ENE_MAG_LANGLEY_775", [7, 7, 5]),
        ("ENE_MAG_LANGLEY_58", [5, 8, 0]),
        ("ENE_MAG_LANGLEY_575", [5, 7, 5]),
        ("BGATE_MAG_7601", [7, 6, 0, 1]),
        ("BGATE_MAG_7651", [7, 6, 5, 1]),
        ("WELT_MAG_8021", [8, 0, 2, 1]),
        ("WELT_MAG_8071", [8, 0, 7, 1]),
        ("ALL_BEARINGS_675_6651_7071", [6, 7, 5, 6, 6, 5, 1, 7, 0, 7, 1]),
    ]
    for sname, seq in base_seqs:
        arr = np.array([seq[i % len(seq)] for i in range(N_K4)], dtype=np.int32)
        cum = np.cumsum(arr)
        for off in range(26):
            add_stream(arr + off, f"B1-per {sname} +{off}")
            add_stream(cum + off, f"B1-cum {sname} +{off}")

    # B2: Cumulative angular / modular rotation keystreams & declination drift
    angles = [
        ("67.5", 67.5),
        ("66.51", 66.51),
        ("70.71", 70.71),
        ("38.9518", 38.9518),
        ("77.1456", 77.1456),
        ("9.5", 9.5),
        ("-9.5", -9.5),
        ("10.0", 10.0),
        ("-10.0", -10.0),
        ("0.5", 0.5),
        ("1.0", 1.0),
        ("11.25", 11.25),
        ("22.5", 22.5),
        ("45.0", 45.0),
        ("77.0(ENE-L9.5)", 77.0),
        ("77.5(ENE-L10)", 77.5),
        ("58.0(ENE+L9.5)", 58.0),
        ("57.5(ENE+L10)", 57.5),
        ("76.01(BG-L9.5)", 76.01),
        ("80.21(WT-L9.5)", 80.21),
        ("67.0(ENE-B0.5)", 67.0),
        ("68.0(ENE+B0.5)", 68.0),
    ]
    for aname, theta in angles:
        for sign_lbl, th in (("+", theta), ("-", -theta)):
            # Sweep initial phase 0..350 step 10 deg, plus exact key bearings
            for start in (0.0, 9.5, 10.0, 38.9518, 66.51, 67.5, 70.71, 77.1456, 350.0, 350.5):
                a_deg = np.mod(start + idx_arr * th, 360.0)
                add_stream(np.round(a_deg * 26.0 / 360.0), f"B2-ang26r {sign_lbl}{aname} s={start}")
                add_stream(np.floor(a_deg * 26.0 / 360.0), f"B2-ang26f {sign_lbl}{aname} s={start}")
                add_stream(np.round(a_deg), f"B2-deg_r {sign_lbl}{aname} s={start}")
                add_stream(np.floor(a_deg), f"B2-deg_f {sign_lbl}{aname} s={start}")
                add_stream(np.floor(a_deg / 11.25), f"B2-pt32 {sign_lbl}{aname} s={start}")

        # Quadratic declination drift: i * theta + i*(i-1)/2 * decl
        for decl in (-10.0, -9.5, -1.0, -0.5, 0.5, 1.0, 9.5, 10.0):
            a_deg = np.mod(idx_arr * theta + 0.5 * idx_arr * (idx_arr - 1.0) * decl, 360.0)
            add_stream(np.round(a_deg * 26.0 / 360.0), f"B2-quad26 {aname} d={decl}")
            add_stream(np.round(a_deg), f"B2-quaddeg {aname} d={decl}")

    # B3a: 32-point, 16-point, 26-point compass rose stepping
    for pts in (32, 16, 26):
        for step in range(1, pts):
            for p0 in range(pts):
                pos = (p0 + np.arange(N_K4, dtype=np.int32) * step) % pts
                add_stream(pos, f"B3-rose{pts} mod26 p0={p0} s={step}")
                if pts != 26:
                    add_stream(np.floor(pos * 26.0 / pts), f"B3-rose{pts} scale26 p0={p0} s={step}")

    # B3b: Box-the-compass running keys (abbreviations & full names, CW & CCW, all 32 starts)
    for alpha_name in ("STD", "KRYPTOS"):
        a_idx = ALPHA_IDX[alpha_name]
        for list_name, words in (("abbr", COMPASS_32_ABBR), ("full", COMPASS_32_FULL)):
            for direction, wlist in (("CW", words), ("CCW", list(reversed(words)))):
                for start_pt in range(32):
                    rotated = wlist[start_pt:] + wlist[:start_pt]
                    joined = "".join(rotated)
                    while len(joined) < N_K4:
                        joined += joined
                    vec = np.array([a_idx[ch] for ch in joined[:N_K4]], dtype=np.int16)
                    add_stream(vec, f"B3-box {list_name}/{direction}/{alpha_name} pt={start_pt}")

    # B4: Declination-shifted K1/K2/Kryptos keyword polyalphabetic
    decl_shifts = (-10, -9, -1, 1, 9, 10, 67, 68, 71)
    k4_pos = np.arange(N_K4, dtype=np.int32)
    for alpha_name in ALPHABETS:
        a_idx = ALPHA_IDX[alpha_name]
        for kw in KEYWORDS[:12]:
            kw_arr = np.array([a_idx[ch] for ch in kw], dtype=np.int32)
            base = kw_arr[k4_pos % len(kw_arr)]
            for d in decl_shifts:
                # Per-character progressive declination shift
                add_stream(base + k4_pos * d, f"B4-char {alpha_name} {kw} d={d}")
                # Per-period declination shift
                add_stream(base + (k4_pos // len(kw_arr)) * d, f"B4-per {alpha_name} {kw} d={d}")
                # Per-sculpture-row (31) declination shift
                add_stream(base + (k4_pos // 31) * d, f"B4-row31 {alpha_name} {kw} d={d}")
            # Alternating Langley (-10/-9) and Berlin (+1) by half (48/49) or row (31)
            for d_lang in (-10, -9):
                half_shift = np.where(k4_pos < 49, d_lang, 1)
                add_stream(base + half_shift, f"B4-half {alpha_name} {kw} L={d_lang}/B=+1")
                alt_shift = np.where((k4_pos % 2) == 0, d_lang, 1)
                add_stream(base + alt_shift, f"B4-alt {alpha_name} {kw} L={d_lang}/B=+1")

    return np.stack(streams, axis=0), names


def run_part_b() -> dict:
    t0 = time.perf_counter()
    keystreams, names = build_compass_keystreams()
    k_count = keystreams.shape[0]
    ks_crib = keystreams[:, CRIB_POS]  # shape (K, 24)

    tested = 0
    best_score = -1
    best_ioc = 0.0
    best_desc = ""
    best_pt = ""
    top_hits: list[tuple[int, float, str, str]] = []

    # Evaluate all keystreams across 6 cipher variants
    for alpha_name in ("KRYPTOS", "STD"):
        k4_arr = K4_NUM[alpha_name]
        k4_crib = k4_arr[CRIB_POS]  # shape (24,)
        pt_crib = CRIB_PT_NUM[alpha_name]

        for mode in MODES:
            dec_crib = decrypt_num(k4_crib[None, :], ks_crib, mode)
            scores = np.sum(dec_crib == pt_crib[None, :], axis=1)
            tested += k_count

            top_indices = np.argsort(-scores)[:3]
            for idx in top_indices:
                sc = int(scores[idx])
                if sc >= max(best_score - 1, 6):
                    pt_arr = decrypt_num(k4_arr, keystreams[idx], mode)
                    pt_str = num_to_text(pt_arr, alpha_name)
                    ioc = index_of_coincidence(pt_str)
                    desc = f"{alpha_name}/{mode} {names[idx]}"
                    top_hits.append((sc, ioc, desc, pt_str))
                    if sc > best_score or (sc == best_score and ioc > best_ioc):
                        best_score, best_ioc, best_desc, best_pt = sc, ioc, desc, pt_str

    # B3c: 32/16/8-point compass rose grid transposition + K1/K2/Kryptos sub
    rose_perms: list[tuple[str, np.ndarray]] = []
    for width in (8, 16, 32):
        # Pad 97 up to next multiple of width (104, 112, 128) or irregular 97-char grid
        # Irregular 97-char columnar read by compass step s coprime to width
        cols: list[list[int]] = [[] for _ in range(width)]
        for i in range(N_K4):
            cols[i % width].append(i)
        for step in range(1, width):
            if math.gcd(step, width) != 1:
                continue
            for start in range(width):
                order = [(start + k * step) % width for k in range(width)]
                perm = np.array([idx for c in order for idx in cols[c]], dtype=np.int16)
                inv_perm = np.empty(N_K4, dtype=np.int16)
                inv_perm[perm] = np.arange(N_K4, dtype=np.int16)
                rose_perms.append((f"B3-grid w={width} s={step} p0={start} fwd", perm))
                rose_perms.append((f"B3-grid w={width} s={step} p0={start} inv", inv_perm))

    rp_arr = np.stack([p for _, p in rose_perms], axis=0)  # shape (R, 97)
    rp_crib = rp_arr[:, CRIB_POS]  # shape (R, 24)
    r_count = rp_arr.shape[0]

    for alpha_name in ALPHABETS:
        a_idx = ALPHA_IDX[alpha_name]
        k4_arr = K4_NUM[alpha_name]
        pt_crib = CRIB_PT_NUM[alpha_name]
        rot_ct_crib = k4_arr[rp_crib]

        for kw in KEYWORDS[:10]:
            kw_nums = np.array([a_idx[ch] for ch in kw], dtype=np.int16)
            key_97 = kw_nums[np.arange(N_K4) % len(kw_nums)]
            key_crib = key_97[CRIB_POS]
            for mode in MODES:
                # Order 1: Trans then Sub
                dec1 = decrypt_num(rot_ct_crib, key_crib[None, :], mode)
                sc1 = np.sum(dec1 == pt_crib[None, :], axis=1)
                tested += r_count
                mi = int(np.argmax(sc1))
                sc = int(sc1[mi])
                if sc >= max(best_score - 1, 6):
                    pt_arr = decrypt_num(k4_arr[rp_arr[mi]], key_97, mode)
                    pt_str = num_to_text(pt_arr, alpha_name)
                    ioc = index_of_coincidence(pt_str)
                    desc = f"{rose_perms[mi][0]} -> {alpha_name}/{mode} kw={kw}"
                    top_hits.append((sc, ioc, desc, pt_str))
                    if sc > best_score or (sc == best_score and ioc > best_ioc):
                        best_score, best_ioc, best_desc, best_pt = sc, ioc, desc, pt_str

                # Order 2: Sub then Trans
                sub_k4 = decrypt_num(k4_arr, key_97, mode)
                dec2 = sub_k4[rp_crib]
                sc2 = np.sum(dec2 == pt_crib[None, :], axis=1)
                tested += r_count
                mi = int(np.argmax(sc2))
                sc = int(sc2[mi])
                if sc >= max(best_score - 1, 6):
                    pt_arr = sub_k4[rp_arr[mi]]
                    pt_str = num_to_text(pt_arr, alpha_name)
                    ioc = index_of_coincidence(pt_str)
                    desc = f"{alpha_name}/{mode} kw={kw} -> {rose_perms[mi][0]}"
                    top_hits.append((sc, ioc, desc, pt_str))
                    if sc > best_score or (sc == best_score and ioc > best_ioc):
                        best_score, best_ioc, best_desc, best_pt = sc, ioc, desc, pt_str

    top_hits.sort(key=lambda x: (-x[0], -x[1]))
    elapsed = time.perf_counter() - t0
    return {
        "keystream_count": k_count,
        "rose_grid_perms": r_count,
        "tested": tested,
        "best_score": best_score,
        "best_ioc": best_ioc,
        "best_desc": best_desc,
        "best_pt": best_pt,
        "top_hits": top_hits[:5],
        "elapsed": elapsed,
    }


def main() -> None:
    t_total = time.perf_counter()
    print("=" * 78)
    print("Experiment H43: K1-K3 Direct Lineage Hybrid & Compass Bearing / Declination")
    print("=" * 78)

    res_a = run_part_a()
    print("\n[Part A] K1/K2 (Quagmire III/Vig/Beau/Var) x K3 Double 90-deg Matrix Rotations")
    print(f"  Composite sizes N      : {COMPOSITE_SIZES}")
    print(f"  Raw rotation configs   : {res_a['raw_rot_configs']:,} (unique 97-char maps: {res_a['unique_mappings']:,})")
    print(f"  Keyword configs tested : {res_a['kw_tested']:,}")
    print(f"  Analytical p=1..15 cfg : {res_a['ana_tested']:,}")
    print(f"  Best keyword crib      : {res_a['kw_best_score']}/24 (IoC={res_a['kw_best_ioc']:.4f})")
    print(f"    Desc : {res_a['kw_best_desc']}")
    print(f"    PT   : {res_a['kw_best_pt']}")
    print("  Top 5 keyword hits:")
    for sc, ioc, desc, pt in res_a["kw_top"]:
        print(f"    {sc:2d}/24 IoC={ioc:.4f} | {desc}")
    print("  Analytical periodic upper bound (max possible over ALL 26^p keys):")
    for p in range(1, 16):
        sc, desc = res_a["ana_best_by_p"][p]
        print(f"    p={p:2d}: max {sc:2d}/24 | {desc}")
    print(f"  Exact 24/24 analytical hits (p=1..15): {len(res_a['ana_exact_24_hits'])}")
    print(f"  Part A elapsed: {res_a['elapsed']:.2f}s")

    res_b = run_part_b()
    print("\n[Part B] Compass Bearing / Magnetic Declination Shifts & 32-Point Compass Rose")
    print(f"  Keystreams generated   : {res_b['keystream_count']:,}")
    print(f"  Compass grid perms     : {res_b['rose_grid_perms']:,}")
    print(f"  Total Part B tested    : {res_b['tested']:,}")
    print(f"  Best Part B crib       : {res_b['best_score']}/24 (IoC={res_b['best_ioc']:.4f})")
    print(f"    Desc : {res_b['best_desc']}")
    print(f"    PT   : {res_b['best_pt']}")
    print("  Top 5 Part B hits:")
    for sc, ioc, desc, pt in res_b["top_hits"]:
        print(f"    {sc:2d}/24 IoC={ioc:.4f} | {desc}")
    print(f"  Part B elapsed: {res_b['elapsed']:.2f}s")

    total_tested = res_a["kw_tested"] + res_a["ana_tested"] + res_b["tested"]
    overall_best = max(res_a["kw_best_score"], res_b["best_score"])
    overall_ioc = (
        res_a["kw_best_ioc"]
        if res_a["kw_best_score"] >= res_b["best_score"]
        else res_b["best_ioc"]
    )
    status = "promising" if (overall_best >= 12 or len(res_a["ana_exact_24_hits"]) > 0) else "ruled_out"

    print("\n" + "=" * 78)
    print(f"SUMMARY H43 | Total tested: {total_tested:,} | Explicit crib_best: {overall_best}/24 "
          f"| IoC: {overall_ioc:.4f} | Analytical 24/24 hits: {len(res_a['ana_exact_24_hits'])} "
          f"| Status: {status} | Elapsed: {time.perf_counter() - t_total:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
