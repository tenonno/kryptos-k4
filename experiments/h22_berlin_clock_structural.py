r"""Experiment H22: Mengenlehreuhr (Berlin Clock) Structural Cryptanalysis for Kryptos K4.

Tests four concrete Berlin Clock (Mengenlehreuhr) structural models derived from
`notes/berlin_clock_deepdive.md`:

  A. 97 = 4x24 + 1 & [1, 4, 4, 11, 4] Irregular Block Transposition:
     - Split K4 into 4 blocks of 24 chars (+ 1 extra char at start, end, or mid).
     - Apply [1, 4, 4, 11, 4] band permutations (5! = 120) within each block and
       across blocks (band-major), all 2^5 = 32 band-reversal masks, 4! = 24
       block permutations, and 4x24 / 24x4 matrix rotations, transposes,
       boustrophedon reads, and cyclic row/column shifts (plus inverses).
     - Combine with periodic Vigenere/Beaufort/Variant (p = 1..15, STD/KRYPTOS)
       in both orders (Sub-then-Trans and Trans-then-Sub).

  B. 24-Lamp Color Mask (`Y RRRR RRRR YYRYYRYYRYY YYYY`):
     - Split K4 into Red (11 lamps) and Yellow (13 lamps) channels cycling every
       24 chars across all 24 phase offsets (0..23), plus 96+1 variants.
     - B1: Binary shift mask (+a on Red, +b on Yellow, all a,b in 0..25),
       including mixed Vig/Beau/Var modes and dual alphabets.
     - B2: Independent periodic ciphers on Red and Yellow channels (Vig/Beau/Var,
       p = 1..12, both channel-local and global position indexing), tracking
       low-period (p <= 5) constrained scores, full p = 1..12 scores, and IoC.
     - B3: All 2,880 Mengenlehreuhr ON/OFF clock states (24h x 60m x 2 sec-lamp)
       as binary shift masks across all 24 phase offsets.

  C. Base-5 Coordinate / Mixed-Radix Masking:
     - Represent letters in Base-5 (q, r) with val = 5*q + r over STD & KRYPTOS:
       * 25-letter Polybius (I/J merged, Z excluded, Q excluded)
       * 26-letter mod-26 (q in 0..5, r in 0..4, 0-indexed and 1-indexed)
     - Test independent periodic shifts mod 5 (or mod 6 for q in 26-letter) on
       q and r for shared periods p = 1..12 and independent pairs (p_q, p_r) in
       1..12 x 1..12 (Vig/Beau/mixed), plus 5x5 Polybius Bifid (p = 2..25, 97).

  D. Historical Berlin Clock Keywords, Dates, & Coordinates:
     - Test 19 core historical keywords/dates/coordinates (+ deepdive extras)
       as Vigenere, Beaufort, Variant, Quagmire III, Quagmire IV, Autokey,
       Columnar Transposition, and 2-stage combinations (Columnar x Sub in both
       orders, Sub x Sub, and Columnar x Periodic p = 1..15).
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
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
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    periodic_ioc,
    quagmire3_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)

N_K4 = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
TOTAL_CRIBS = len(CRIB_POS)  # 24

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
CT_ARR: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
PT_CRIB_ARR: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)
    for name in ALPHABETS
}

# 24-lamp Mengenlehreuhr pattern: [1, 4, 4, 11, 4]
LAMP_BANDS = (1, 4, 4, 11, 4)
LAMP_BAND_SLICES = (
    (0, 1),
    (1, 5),
    (5, 9),
    (9, 20),
    (20, 24),
)
COLOR_PATTERN_24 = "Y" + "RRRR" + "RRRR" + "YYRYYRYYRYY" + "YYYY"
assert len(COLOR_PATTERN_24) == 24
assert COLOR_PATTERN_24.count("R") == 11
assert COLOR_PATTERN_24.count("Y") == 13

# Precomputed fixed residue buckets for p = 1..15 on CRIB_POS
FIXED_BUCKETS: dict[int, list[np.ndarray]] = {
    p: [np.where(CRIB_POS % p == r)[0] for r in range(p) if np.any(CRIB_POS % p == r)]
    for p in range(1, 16)
}


def _reconstruct_periodic_pt(
    ct_vals: np.ndarray,
    perm: np.ndarray,
    alpha_name: str,
    mode: str,
    period: int,
    sub_on_ct: bool,
) -> tuple[str, int, float]:
    """Reconstruct optimal periodic-key plaintext for a given permutation and mode."""
    alpha = ALPHABETS[alpha_name]
    pt_crib = PT_CRIB_ARR[alpha_name]
    c_at_crib = ct_vals[perm[CRIB_POS]]
    if mode == "vigenere":
        k_req = (c_at_crib - pt_crib) % 26
    elif mode == "beaufort":
        k_req = (c_at_crib + pt_crib) % 26
    else:  # variant
        k_req = (pt_crib - c_at_crib) % 26

    key_pos_crib = (perm[CRIB_POS] % period) if sub_on_ct else (CRIB_POS % period)
    key = np.zeros(period, dtype=np.int16)
    for r in range(period):
        vals = k_req[key_pos_crib == r]
        if len(vals) > 0:
            key[r] = Counter(vals.tolist()).most_common(1)[0][0]

    all_pos = np.arange(N_K4, dtype=np.int32)
    c_aligned = ct_vals[perm]
    k_idx = (perm % period) if sub_on_ct else (all_pos % period)
    k_stream = key[k_idx]

    if mode == "vigenere":
        p_vals = (c_aligned - k_stream) % 26
    elif mode == "beaufort":
        p_vals = (k_stream - c_aligned) % 26
    else:
        p_vals = (c_aligned + k_stream) % 26

    pt = "".join(alpha[int(v)] for v in p_vals)
    matched, _ = check_cribs(pt)
    ioc = index_of_coincidence(pt)
    return pt, matched, ioc


def _score_batch_fixed_buckets(k_mat: np.ndarray, period: int) -> np.ndarray:
    """Vectorized max-agreement crib score for (M, 24) key matrix under fixed CRIB_POS % p."""
    m = k_mat.shape[0]
    scores = np.zeros(m, dtype=np.int16)
    for bucket in FIXED_BUCKETS[period]:
        if len(bucket) == 1:
            scores += 1
        else:
            sub = k_mat[:, bucket]  # (M, b)
            # Pairwise equality within bucket -> max count per row
            eq = sub[:, :, None] == sub[:, None, :]  # (M, b, b)
            scores += eq.sum(axis=2).max(axis=1).astype(np.int16)
    return scores


def _score_batch_dynamic_buckets(
    k_mat: np.ndarray, pos_mat: np.ndarray, period: int
) -> np.ndarray:
    """Vectorized max-agreement crib score for (M, 24) when residue depends on perm."""
    res = pos_mat % period  # (M, 24)
    same_bucket = res[:, :, None] == res[:, None, :]  # (M, 24, 24)
    same_key = k_mat[:, :, None] == k_mat[:, None, :]  # (M, 24, 24)
    counts = (same_bucket & same_key).sum(axis=2)  # (M, 24)
    # Sum max count over each residue r in 0..period-1
    m = k_mat.shape[0]
    scores = np.zeros(m, dtype=np.int16)
    for r in range(period):
        mask = res == r
        # Where mask is False, set count to 0; max over axis 1 gives bucket max (0 if empty)
        scores += np.where(mask, counts, 0).max(axis=1).astype(np.int16)
    return scores


# =============================================================================
# SECTION A: 97 = 4x24 + 1 & [1, 4, 4, 11, 4] Irregular Block Transposition
# =============================================================================


def _generate_section_a_perms() -> list[tuple[str, np.ndarray]]:
    """Generate Berlin Clock 97 = 4x24 + 1 & [1,4,4,11,4] permutations."""
    perms_dict: dict[bytes, tuple[str, np.ndarray]] = {}

    def add_perm(label: str, p: list[int] | np.ndarray, include_inv: bool = True) -> None:
        arr = np.asarray(p, dtype=np.int32)
        assert arr.shape == (N_K4,)
        key = arr.tobytes()
        if key not in perms_dict:
            perms_dict[key] = (label, arr)
        if include_inv:
            inv = np.empty(N_K4, dtype=np.int32)
            inv[arr] = np.arange(N_K4, dtype=np.int32)
            inv_key = inv.tobytes()
            if inv_key not in perms_dict:
                perms_dict[inv_key] = (f"inv({label})", inv)

    extra_configs = [
        ("start", 0, list(range(1, 97))),
        ("end", 96, list(range(0, 96))),
        ("mid", 48, list(range(0, 48)) + list(range(49, 97))),
    ]

    def wrap_body(extra_name: str, extra_idx: int, body_perm: list[int]) -> list[int]:
        if extra_name == "start":
            return [extra_idx] + body_perm
        if extra_name == "end":
            return body_perm + [extra_idx]
        return body_perm[:48] + [extra_idx] + body_perm[48:]

    all_5_perms = list(permutations(range(5)))
    all_4_perms = list(permutations(range(4)))

    for extra_name, extra_idx, body in extra_configs:
        blocks = [body[b * 24 : (b + 1) * 24] for b in range(4)]

        # 1. All 5! = 120 band permutations within each 24-char block
        for bp in all_5_perms:
            out: list[int] = []
            for blk in blocks:
                for b_idx in bp:
                    s, e = LAMP_BAND_SLICES[b_idx]
                    out.extend(blk[s:e])
            add_perm(f"band_inblk_{extra_name}_{bp}", wrap_body(extra_name, extra_idx, out))

        # 2. All 5! = 120 band permutations band-major across the 4 blocks
        for bp in all_5_perms:
            out = []
            for b_idx in bp:
                s, e = LAMP_BAND_SLICES[b_idx]
                for blk in blocks:
                    out.extend(blk[s:e])
            add_perm(f"band_major_{extra_name}_{bp}", wrap_body(extra_name, extra_idx, out))

        # 3. All 2^5 = 32 band-reversal masks (forward & reversed band order)
        for rev_order in (False, True):
            band_seq = (4, 3, 2, 1, 0) if rev_order else (0, 1, 2, 3, 4)
            for mask in range(32):
                out = []
                for blk in blocks:
                    for b_idx in band_seq:
                        s, e = LAMP_BAND_SLICES[b_idx]
                        seg = blk[s:e]
                        if (mask >> b_idx) & 1:
                            seg = seg[::-1]
                        out.extend(seg)
                tag = "rev" if rev_order else "fwd"
                add_perm(
                    f"band_flip_{extra_name}_{tag}_{mask:05b}",
                    wrap_body(extra_name, extra_idx, out),
                )

        # 4. All 4! = 24 block permutations (normal, block-reversed, band-reversed)
        for blkp in all_4_perms:
            out_n = [x for bi in blkp for x in blocks[bi]]
            add_perm(f"blk_perm_{extra_name}_{blkp}", wrap_body(extra_name, extra_idx, out_n))
            out_r = [x for bi in blkp for x in blocks[bi][::-1]]
            add_perm(f"blk_perm_rev_{extra_name}_{blkp}", wrap_body(extra_name, extra_idx, out_r))

        # 5. 4x24 and 24x4 matrix rotations, transposes, boustrophedon, cyclic shifts
        grid_4x24 = np.array(body, dtype=np.int32).reshape(4, 24)
        grid_24x4 = np.array(body, dtype=np.int32).reshape(24, 4)

        for gname, g in (("4x24", grid_4x24), ("24x4", grid_24x4)):
            # Standard orientations & transpose
            variants = {
                "T": g.T.flatten(),
                "rot90": np.rot90(g, 1).flatten(),
                "rot180": np.rot90(g, 2).flatten(),
                "rot270": np.rot90(g, 3).flatten(),
                "fliplr": np.fliplr(g).flatten(),
                "flipud": np.flipud(g).flatten(),
                "T_fliplr": np.fliplr(g.T).flatten(),
                "T_flipud": np.flipud(g.T).flatten(),
            }
            # Boustrophedon row-read and col-read
            boustro_r = np.concatenate([
                g[r] if r % 2 == 0 else g[r, ::-1] for r in range(g.shape[0])
            ])
            boustro_c = np.concatenate([
                g[:, c] if c % 2 == 0 else g[::-1, c] for c in range(g.shape[1])
            ])
            variants["boustro_row"] = boustro_r
            variants["boustro_col"] = boustro_c

            for vname, flat in variants.items():
                add_perm(
                    f"mat_{gname}_{vname}_{extra_name}",
                    wrap_body(extra_name, extra_idx, flat.tolist()),
                )

        # Cyclic column shifts on 4x24 (read by col and by row)
        for shift in range(1, 24):
            rolled = np.roll(grid_4x24, shift, axis=1)
            add_perm(
                f"mat_4x24_cshift{shift}_col_{extra_name}",
                wrap_body(extra_name, extra_idx, rolled.T.flatten().tolist()),
            )
            add_perm(
                f"mat_4x24_cshift{shift}_row_{extra_name}",
                wrap_body(extra_name, extra_idx, rolled.flatten().tolist()),
            )

    return list(perms_dict.values())


def run_section_a() -> dict:
    t0 = time.perf_counter()
    perms_list = _generate_section_a_perms()
    m = len(perms_list)
    perm_mat = np.stack([p for _, p in perms_list], axis=0)  # (M, 97)
    crib_perm_mat = perm_mat[:, CRIB_POS]  # (M, 24)

    best_overall = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_by_period: dict[int, dict] = {}
    best_periodic_ioc = {"ioc": 0.0, "period": 0, "desc": ""}

    # Check periodic IoC of transposed CT for a quick structural signal (p=1..15)
    # Using STD indices directly
    tested = 0
    batch_size = 512

    for alpha_name in ("STD", "KRYPTOS"):
        ct_vals = CT_ARR[alpha_name]
        pt_crib = PT_CRIB_ARR[alpha_name]
        c_crib_all = ct_vals[crib_perm_mat]  # (M, 24)

        for mode in ("vigenere", "beaufort", "variant"):
            if mode == "vigenere":
                k_all = (c_crib_all - pt_crib[None, :]) % 26
            elif mode == "beaufort":
                k_all = (c_crib_all + pt_crib[None, :]) % 26
            else:
                k_all = (pt_crib[None, :] - c_crib_all) % 26

            for period in range(1, 16):
                # 1. Sub on PT positions (fixed buckets)
                scores_pt = _score_batch_fixed_buckets(k_all, period)
                tested += m
                idx_max = int(np.argmax(scores_pt))
                sc_max = int(scores_pt[idx_max])
                if period not in best_by_period or sc_max > best_by_period[period]["crib"]:
                    best_by_period[period] = {
                        "crib": sc_max,
                        "idx": idx_max,
                        "alpha": alpha_name,
                        "mode": mode,
                        "sub_on_ct": False,
                    }

                # 2. Sub on CT positions (dynamic buckets, batched)
                best_ct_sc = -1
                best_ct_idx = 0
                for start in range(0, m, batch_size):
                    end = min(start + batch_size, m)
                    sc_b = _score_batch_dynamic_buckets(
                        k_all[start:end], crib_perm_mat[start:end], period
                    )
                    loc_i = int(np.argmax(sc_b))
                    loc_sc = int(sc_b[loc_i])
                    if loc_sc > best_ct_sc:
                        best_ct_sc = loc_sc
                        best_ct_idx = start + loc_i
                tested += m
                if best_ct_sc > best_by_period[period]["crib"]:
                    best_by_period[period] = {
                        "crib": best_ct_sc,
                        "idx": best_ct_idx,
                        "alpha": alpha_name,
                        "mode": mode,
                        "sub_on_ct": True,
                    }

    # Reconstruct full PT & IoC for each period's best hit
    for period, info in sorted(best_by_period.items()):
        label, perm = perms_list[info["idx"]]
        pt, matched, ioc = _reconstruct_periodic_pt(
            CT_ARR[info["alpha"]],
            perm,
            info["alpha"],
            info["mode"],
            period,
            info["sub_on_ct"],
        )
        order_str = "Sub->Trans" if info["sub_on_ct"] else "Trans->Sub"
        desc = f"{label} | {info['alpha']}/{info['mode']} p={period} ({order_str})"
        info["pt"] = pt
        info["ioc"] = ioc
        info["desc"] = desc
        assert matched == info["crib"]
        if (matched > best_overall["crib"]) or (
            matched == best_overall["crib"] and ioc > best_overall["ioc"]
        ):
            best_overall = {"crib": matched, "ioc": ioc, "desc": desc, "pt": pt}

    # Also check best low-period (p <= 7) hit (genuinely constrained)
    best_low_p = max(
        (best_by_period[p] for p in range(1, 8)),
        key=lambda d: (d["crib"], d["ioc"]),
    )

    elapsed = time.perf_counter() - t0
    return {
        "name": "A. 97=4x24+1 & [1,4,4,11,4] Irregular Transposition",
        "unique_perms": m,
        "tested": tested,
        "crib_best": best_overall["crib"],
        "ioc": best_overall["ioc"],
        "best_desc": best_overall["desc"],
        "best_pt": best_overall["pt"],
        "best_low_p": {
            "crib": best_low_p["crib"],
            "ioc": best_low_p["ioc"],
            "desc": best_low_p["desc"],
        },
        "by_period": {p: (d["crib"], round(d["ioc"], 4)) for p, d in best_by_period.items()},
        "elapsed": elapsed,
    }


# =============================================================================
# SECTION B: 24-Lamp Color Mask (`Y RRRR RRRR YYRYYRYYRYY YYYY`)
# =============================================================================


def _berlin_clock_state_mask(hour: int, minute: int, sec_on: int) -> np.ndarray:
    """Return 24-element boolean ON/OFF mask for Mengenlehreuhr at (hour, minute, sec_on)."""
    mask = np.zeros(24, dtype=bool)
    mask[0] = bool(sec_on)
    h5 = hour // 5  # 0..4
    h1 = hour % 5   # 0..4
    m5 = minute // 5  # 0..11
    m1 = minute % 5   # 0..4
    mask[1 : 1 + h5] = True
    mask[5 : 5 + h1] = True
    mask[9 : 9 + m5] = True
    mask[20 : 20 + m1] = True
    return mask


def run_section_b() -> dict:
    t0 = time.perf_counter()
    tested = 0

    color_is_red_24 = np.array([ch == "R" for ch in COLOR_PATTERN_24], dtype=bool)

    # --- B1: Binary Shift Mask (+a on Red, +b on Yellow, all a,b in 0..25) ---
    b1_best = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}
    channel_ioc_best = {"ioc_r": 0.0, "ioc_y": 0.0, "phi": 0}

    # Pre-build mask variants: 24 cyclic phases on 97 chars, plus 96+1 (start/end skipped)
    mask_variants: list[tuple[str, np.ndarray]] = []
    pos_all = np.arange(N_K4, dtype=np.int32)
    for phi in range(24):
        m_full = color_is_red_24[(pos_all + phi) % 24]
        mask_variants.append((f"cyc_phi{phi}", m_full))
    # 96+1: index 0 fixed Y (or R), indices 1..96 cycle 0..23
    for phi in range(24):
        m_s = np.zeros(N_K4, dtype=bool)
        m_s[1:] = color_is_red_24[(np.arange(96) + phi) % 24]
        mask_variants.append((f"skip0_phi{phi}", m_s))

    # Measure channel-only IoC for the 24 cyclic phases
    for phi in range(24):
        m_full = color_is_red_24[(pos_all + phi) % 24]
        r_str = "".join(K4_CIPHERTEXT[i] for i in range(N_K4) if m_full[i])
        y_str = "".join(K4_CIPHERTEXT[i] for i in range(N_K4) if not m_full[i])
        ir = index_of_coincidence(r_str)
        iy = index_of_coincidence(y_str)
        if max(ir, iy) > max(channel_ioc_best["ioc_r"], channel_ioc_best["ioc_y"]):
            channel_ioc_best = {"ioc_r": ir, "ioc_y": iy, "phi": phi}

    mode_pairs = [
        ("vigenere", "vigenere"),
        ("beaufort", "beaufort"),
        ("variant", "variant"),
        ("vigenere", "beaufort"),
        ("beaufort", "vigenere"),
    ]
    alpha_pairs = [("STD", "STD"), ("KRYPTOS", "KRYPTOS"), ("STD", "KRYPTOS"), ("KRYPTOS", "STD")]

    for m_name, is_red_all in mask_variants:
        is_red_crib = is_red_all[CRIB_POS]
        r_idx = np.where(is_red_crib)[0]
        y_idx = np.where(~is_red_crib)[0]

        for a_r, a_y in alpha_pairs:
            ct_r = CT_ARR[a_r]
            ct_y = CT_ARR[a_y]
            pt_r = PT_CRIB_ARR[a_r][r_idx]
            pt_y = PT_CRIB_ARR[a_y][y_idx]
            cr_crib = ct_r[CRIB_POS[r_idx]]
            cy_crib = ct_y[CRIB_POS[y_idx]]

            for mode_r, mode_y in mode_pairs:
                tested += 26 * 26  # exact equivalence to testing all (a, b) in 0..25^2
                kr = (cr_crib - pt_r) % 26 if mode_r == "vigenere" else (
                    (cr_crib + pt_r) % 26 if mode_r == "beaufort" else (pt_r - cr_crib) % 26
                )
                ky = (cy_crib - pt_y) % 26 if mode_y == "vigenere" else (
                    (cy_crib + pt_y) % 26 if mode_y == "beaufort" else (pt_y - cy_crib) % 26
                )
                c_r = Counter(kr.tolist())
                c_y = Counter(ky.tolist())
                best_a, sc_r = c_r.most_common(1)[0] if c_r else (0, 0)
                best_b, sc_y = c_y.most_common(1)[0] if c_y else (0, 0)
                tot = sc_r + sc_y
                if tot >= b1_best["crib"]:
                    # Reconstruct full PT
                    al_r, al_y = ALPHABETS[a_r], ALPHABETS[a_y]
                    chars = []
                    for i in range(N_K4):
                        if is_red_all[i]:
                            cv = int(ct_r[i])
                            pv = (cv - best_a) % 26 if mode_r == "vigenere" else (
                                (best_a - cv) % 26 if mode_r == "beaufort" else (cv + best_a) % 26
                            )
                            chars.append(al_r[pv])
                        else:
                            cv = int(ct_y[i])
                            pv = (cv - best_b) % 26 if mode_y == "vigenere" else (
                                (best_b - cv) % 26 if mode_y == "beaufort" else (cv + best_b) % 26
                            )
                            chars.append(al_y[pv])
                    pt = "".join(chars)
                    ioc = index_of_coincidence(pt)
                    if (tot > b1_best["crib"]) or (tot == b1_best["crib"] and ioc > b1_best["ioc"]):
                        b1_best = {
                            "crib": tot,
                            "ioc": ioc,
                            "desc": (
                                f"B1 {m_name} R={a_r}/{mode_r}(+{best_a}) "
                                f"Y={a_y}/{mode_y}(+{best_b})"
                            ),
                            "pt": pt,
                        }

    # --- B2: Dual-Channel Independent Periodic Ciphers (p_R, p_Y in 1..12) ---
    b2_best_low = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}   # p_R, p_Y <= 5
    b2_best_all = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}   # p_R, p_Y <= 12

    for phi in range(24):
        is_red_all = color_is_red_24[(pos_all + phi) % 24]
        red_positions = np.where(is_red_all)[0]
        yel_positions = np.where(~is_red_all)[0]
        red_local_map = {int(pos): idx for idx, pos in enumerate(red_positions)}
        yel_local_map = {int(pos): idx for idx, pos in enumerate(yel_positions)}

        is_red_crib = is_red_all[CRIB_POS]
        r_c_idx = np.where(is_red_crib)[0]
        y_c_idx = np.where(~is_red_crib)[0]
        r_c_global = CRIB_POS[r_c_idx]
        y_c_global = CRIB_POS[y_c_idx]
        r_c_local = np.array([red_local_map[int(p)] for p in r_c_global], dtype=np.int32)
        y_c_local = np.array([yel_local_map[int(p)] for p in y_c_global], dtype=np.int32)

        for idx_mode in ("local", "global"):
            r_kpos = r_c_local if idx_mode == "local" else r_c_global
            y_kpos = y_c_local if idx_mode == "local" else y_c_global

            for alpha_name in ("STD", "KRYPTOS"):
                ct_v = CT_ARR[alpha_name]
                pt_r = PT_CRIB_ARR[alpha_name][r_c_idx]
                pt_y = PT_CRIB_ARR[alpha_name][y_c_idx]
                cr = ct_v[r_c_global]
                cy = ct_v[y_c_global]

                # Precompute best score & key for each (mode, p) independently per channel
                r_res: dict[tuple[str, int], tuple[int, np.ndarray]] = {}
                y_res: dict[tuple[str, int], tuple[int, np.ndarray]] = {}

                for mode in ("vigenere", "beaufort", "variant"):
                    kr = (cr - pt_r) % 26 if mode == "vigenere" else (
                        (cr + pt_r) % 26 if mode == "beaufort" else (pt_r - cr) % 26
                    )
                    ky = (cy - pt_y) % 26 if mode == "vigenere" else (
                        (cy + pt_y) % 26 if mode == "beaufort" else (pt_y - cy) % 26
                    )
                    for p in range(1, 13):
                        # Red channel
                        sc_r = 0
                        key_r = np.zeros(p, dtype=np.int16)
                        for r in range(p):
                            vals = kr[r_kpos % p == r]
                            if len(vals) > 0:
                                kv, cnt = Counter(vals.tolist()).most_common(1)[0]
                                key_r[r] = kv
                                sc_r += cnt
                        r_res[(mode, p)] = (sc_r, key_r)

                        # Yellow channel
                        sc_y = 0
                        key_y = np.zeros(p, dtype=np.int16)
                        for r in range(p):
                            vals = ky[y_kpos % p == r]
                            if len(vals) > 0:
                                kv, cnt = Counter(vals.tolist()).most_common(1)[0]
                                key_y[r] = kv
                                sc_y += cnt
                        y_res[(mode, p)] = (sc_y, key_y)

                # Combine (mode_r, p_r) x (mode_y, p_y)
                # Count all 3x12 x 3x12 = 1296 combinations
                tested += 3 * 12 * 3 * 12
                for max_p, target in ((5, b2_best_low), (12, b2_best_all)):
                    best_r_key = max(
                        ((m, p) for m in ("vigenere", "beaufort", "variant") for p in range(1, max_p + 1)),
                        key=lambda k: r_res[k][0],
                    )
                    best_y_key = max(
                        ((m, p) for m in ("vigenere", "beaufort", "variant") for p in range(1, max_p + 1)),
                        key=lambda k: y_res[k][0],
                    )
                    tot = r_res[best_r_key][0] + y_res[best_y_key][0]
                    if tot >= target["crib"]:
                        mr, pr = best_r_key
                        my, py = best_y_key
                        key_r = r_res[best_r_key][1]
                        key_y = y_res[best_y_key][1]
                        al = ALPHABETS[alpha_name]
                        chars = []
                        for i in range(N_K4):
                            cv = int(ct_v[i])
                            if is_red_all[i]:
                                kv = int(key_r[(red_local_map[i] if idx_mode == "local" else i) % pr])
                                pv = (cv - kv) % 26 if mr == "vigenere" else (
                                    (kv - cv) % 26 if mr == "beaufort" else (cv + kv) % 26
                                )
                            else:
                                kv = int(key_y[(yel_local_map[i] if idx_mode == "local" else i) % py])
                                pv = (cv - kv) % 26 if my == "vigenere" else (
                                    (kv - cv) % 26 if my == "beaufort" else (cv + kv) % 26
                                )
                            chars.append(al[pv])
                        pt = "".join(chars)
                        ioc = index_of_coincidence(pt)
                        if (tot > target["crib"]) or (tot == target["crib"] and ioc > target["ioc"]):
                            target["crib"] = tot
                            target["ioc"] = ioc
                            target["desc"] = (
                                f"B2 phi={phi} {idx_mode} {alpha_name} "
                                f"R={mr}(p={pr}) Y={my}(p={py})"
                            )
                            target["pt"] = pt

    # --- B3: All 2,880 Mengenlehreuhr Clock States as Binary Shift Masks ---
    b3_best = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}
    # Unique 24-bit clock states (24h x 60m x 2 sec_on -> many share m5/m1/h5/h1? No, all 2880 are distinct!)
    # Actually 24h has 0..23 plus 24:00 -> 2882 states.
    states = []
    state_labels = []
    for h in range(25):
        for mn in range(60):
            if h == 24 and mn > 0:
                break
            for sec in (0, 1):
                states.append(_berlin_clock_state_mask(h, mn, sec))
                state_labels.append(f"{h:02d}:{mn:02d}:s{sec}")
    state_mat = np.stack(states, axis=0)  # (2882, 24)

    for alpha_name in ("STD", "KRYPTOS"):
        ct_v = CT_ARR[alpha_name][CRIB_POS]
        pt_v = PT_CRIB_ARR[alpha_name]
        for mode in ("vigenere", "beaufort"):
            k_req = (ct_v - pt_v) % 26 if mode == "vigenere" else (ct_v + pt_v) % 26
            # Precompute one-hot (24, 26) for k_req
            oh = np.zeros((24, 26), dtype=np.int16)
            oh[np.arange(24), k_req] = 1
            for phi in range(24):
                crib_mod = (CRIB_POS + phi) % 24
                m_on = state_mat[:, crib_mod].astype(np.int16)  # (2882, 24)
                m_off = 1 - m_on
                # Counts per key value: (2882, 26)
                cnt_on = m_on @ oh
                cnt_off = m_off @ oh
                sc = cnt_on.max(axis=1) + cnt_off.max(axis=1)
                tested += state_mat.shape[0] * 26 * 26
                idx_max = int(np.argmax(sc))
                sc_max = int(sc[idx_max])
                if sc_max > b3_best["crib"]:
                    a_best = int(np.argmax(cnt_on[idx_max]))
                    b_best = int(np.argmax(cnt_off[idx_max]))
                    mask_full = state_mat[idx_max][(pos_all + phi) % 24]
                    cv_all = CT_ARR[alpha_name]
                    kv_all = np.where(mask_full, a_best, b_best)
                    pv_all = (cv_all - kv_all) % 26 if mode == "vigenere" else (kv_all - cv_all) % 26
                    al = ALPHABETS[alpha_name]
                    pt = "".join(al[int(v)] for v in pv_all)
                    b3_best = {
                        "crib": sc_max,
                        "ioc": index_of_coincidence(pt),
                        "desc": (
                            f"B3 time={state_labels[idx_max]} phi={phi} {alpha_name}/{mode} "
                            f"ON=+{a_best} OFF=+{b_best}"
                        ),
                        "pt": pt,
                    }

    elapsed = time.perf_counter() - t0
    return {
        "name": "B. 24-Lamp Color Mask (Red/Yellow 2-Channel & Clock States)",
        "tested": tested,
        "b1_binary": b1_best,
        "b2_periodic_low": b2_best_low,
        "b2_periodic_all": b2_best_all,
        "b3_clock_states": b3_best,
        "channel_ioc_best": channel_ioc_best,
        "elapsed": elapsed,
    }


# =============================================================================
# SECTION C: Base-5 Coordinate / Mixed-Radix Masking & Polybius Bifid
# =============================================================================


def _make_polybius_25(alpha: str, merge_mode: str) -> tuple[str, dict[str, int]]:
    """Build 25-char Polybius square and char->0..24 mapping."""
    if merge_mode == "IJ":
        sq = "".join(ch for ch in alpha if ch != "J")
        mp = {ch: i for i, ch in enumerate(sq)}
        mp["J"] = mp["I"]
    elif merge_mode == "Z_TO_Y":
        sq = "".join(ch for ch in alpha if ch != "Z")
        mp = {ch: i for i, ch in enumerate(sq)}
        mp["Z"] = mp["Y"]
    else:  # Q_TO_K
        sq = "".join(ch for ch in alpha if ch != "Q")
        mp = {ch: i for i, ch in enumerate(sq)}
        mp["Q"] = mp["K"]
    assert len(sq) == 25
    return sq, mp


def _bifid_decrypt(ct: str, sq: str, mp: dict[str, int], period: int) -> str:
    """Standard 5x5 Polybius Bifid decryption with given period."""
    n = len(ct)
    out = []
    for start in range(0, n, period):
        blk = ct[start : start + period]
        coords = []
        for ch in blk:
            v = mp[ch]
            coords.append(v // 5)
            coords.append(v % 5)
        half = len(blk)
        rows = coords[:half]
        cols = coords[half:]
        for r, c in zip(rows, cols):
            out.append(sq[5 * r + c])
    return "".join(out)


def run_section_c() -> dict:
    t0 = time.perf_counter()
    tested = 0

    best_shared_low = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}   # p <= 6
    best_shared_all = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}   # p <= 12
    best_indep_low = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}    # p_q, p_r <= 6
    best_indep_all = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}    # p_q, p_r <= 12
    best_bifid = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}

    # 1. Base-5 (q, r) independent periodic shifts
    # Encodings:
    #   (a) 25-letter Polybius (IJ, Z_TO_Y, Q_TO_K) -> q in 0..4 (mod 5), r in 0..4 (mod 5)
    #   (b) 26-letter mod-26 (offset 0 and offset 1) -> q in 0..5 (mod 6), r in 0..4 (mod 5)
    encodings = []
    for alpha_name, alpha in ALPHABETS.items():
        for merge_mode in ("IJ", "Z_TO_Y", "Q_TO_K"):
            sq, mp = _make_polybius_25(alpha, merge_mode)
            ct_v = np.array([mp[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
            pt_v = np.array([mp[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)
            encodings.append((f"{alpha_name}_{merge_mode}_25", sq, ct_v, pt_v, 5, 5, 0))
        for offset in (0, 1):
            ct_v = CT_ARR[alpha_name] + offset
            pt_v = PT_CRIB_ARR[alpha_name] + offset
            encodings.append((f"{alpha_name}_26_off{offset}", alpha, ct_v, pt_v, 6, 5, offset))

    modes_qr = [
        ("vig", "vig"),
        ("beau", "beau"),
        ("vig", "beau"),
        ("beau", "vig"),
    ]

    for enc_name, sq_or_alpha, ct_v, pt_v, mod_q, mod_r, offset in encodings:
        cq_all = ct_v // 5
        cr_all = ct_v % 5
        cq_crib = cq_all[CRIB_POS]
        cr_crib = cr_all[CRIB_POS]
        pq_crib = pt_v // 5
        pr_crib = pt_v % 5

        for mq, mr in modes_qr:
            kq_req = (cq_crib - pq_crib) % mod_q if mq == "vig" else (cq_crib + pq_crib) % mod_q
            kr_req = (cr_crib - pr_crib) % mod_r if mr == "vig" else (cr_crib + pr_crib) % mod_r

            # Precompute optimal key and match mask for each p in 1..12
            q_match: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            r_match: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for p in range(1, 13):
                key_q = np.zeros(p, dtype=np.int16)
                key_r = np.zeros(p, dtype=np.int16)
                for b in range(p):
                    idx_b = np.where(CRIB_POS % p == b)[0]
                    if len(idx_b) > 0:
                        key_q[b] = Counter(kq_req[idx_b].tolist()).most_common(1)[0][0]
                        key_r[b] = Counter(kr_req[idx_b].tolist()).most_common(1)[0][0]
                qm = (kq_req == key_q[CRIB_POS % p])
                rm = (kr_req == key_r[CRIB_POS % p])
                q_match[p] = (qm, key_q)
                r_match[p] = (rm, key_r)

            for pq in range(1, 13):
                qm, key_q = q_match[pq]
                for pr in range(1, 13):
                    rm, key_r = r_match[pr]
                    tested += 1
                    joint_sc = int(np.sum(qm & rm))

                    # Check whether to reconstruct PT
                    is_shared = (pq == pr)
                    need_check = False
                    if is_shared:
                        if pq <= 6 and joint_sc >= best_shared_low["crib"]:
                            need_check = True
                        if joint_sc >= best_shared_all["crib"]:
                            need_check = True
                    if pq <= 6 and pr <= 6 and joint_sc >= best_indep_low["crib"]:
                        need_check = True
                    if joint_sc >= best_indep_all["crib"]:
                        need_check = True

                    if need_check:
                        pos_all = np.arange(N_K4, dtype=np.int32)
                        kq_s = key_q[pos_all % pq]
                        kr_s = key_r[pos_all % pr]
                        pq_all = (cq_all - kq_s) % mod_q if mq == "vig" else (kq_s - cq_all) % mod_q
                        pr_all = (cr_all - kr_s) % mod_r if mr == "vig" else (kr_s - cr_all) % mod_r
                        val_all = pq_all * 5 + pr_all - offset
                        if len(sq_or_alpha) == 25:
                            pt = "".join(sq_or_alpha[int(v) % 25] for v in val_all)
                        else:
                            pt = "".join(
                                sq_or_alpha[int(v)] if 0 <= int(v) < 26 else "?"
                                for v in val_all
                            )
                        matched, _ = check_cribs(pt)
                        ioc = index_of_coincidence(pt)
                        desc = f"{enc_name} q={mq}(p={pq}) r={mr}(p={pr})"

                        def upd(target: dict) -> None:
                            if (matched > target["crib"]) or (
                                matched == target["crib"] and ioc > target["ioc"]
                            ):
                                target.update({"crib": matched, "ioc": ioc, "desc": desc, "pt": pt})

                        if is_shared:
                            if pq <= 6:
                                upd(best_shared_low)
                            upd(best_shared_all)
                        if pq <= 6 and pr <= 6:
                            upd(best_indep_low)
                        upd(best_indep_all)

    # 2. 5x5 Polybius Bifid (periods 2..25 and 97)
    bifid_periods = list(range(2, 26)) + [97]
    for alpha_name, alpha in ALPHABETS.items():
        for merge_mode in ("IJ", "Z_TO_Y", "Q_TO_K"):
            sq, mp = _make_polybius_25(alpha, merge_mode)
            for p in bifid_periods:
                pt = _bifid_decrypt(K4_CIPHERTEXT, sq, mp, p)
                matched, _ = check_cribs(pt)
                ioc = index_of_coincidence(pt)
                tested += 1
                if (matched > best_bifid["crib"]) or (
                    matched == best_bifid["crib"] and ioc > best_bifid["ioc"]
                ):
                    best_bifid = {
                        "crib": matched,
                        "ioc": ioc,
                        "desc": f"Bifid {alpha_name}/{merge_mode} p={p}",
                        "pt": pt,
                    }

    elapsed = time.perf_counter() - t0
    return {
        "name": "C. Base-5 Coordinate / Mixed-Radix Masking & Bifid",
        "tested": tested,
        "shared_low": best_shared_low,
        "shared_all": best_shared_all,
        "indep_low": best_indep_low,
        "indep_all": best_indep_all,
        "bifid": best_bifid,
        "elapsed": elapsed,
    }


# =============================================================================
# SECTION D: Historical Berlin Clock Keywords, Dates, & Coordinates
# =============================================================================

BERLIN_ALPHA_KEYS = [
    "MENGENLEHREUHR",
    "DIETERBINNINGER",
    "KURFUERSTENDAMM",
    "KURFURSTENDAMM",
    "UHLANDSTRASSE",
    "EUROPACENTER",
    "WELTZEITUHR",
    "ERICHJOHN",
    "ALEXANDERPLATZ",
    "BRANDENBURGERTOR",
    "GEDAECHTNISKIRCHE",
    "FERNSEHTURM",
    "BERLINWALL",
    "NOVEMBER",
    # Deepdive extras
    "BINNINGER",
    "BUDAPESTERSTRASSE",
    "URANIAWELTZEITUHR",
    "BRANDENBURGGATE",
    "BERLINERDOM",
    "REICHSTAG",
    "BERNARDGITTON",
    "FLIESSENDENZEIT",
    "NORMALUHR",
    "DIEWENDE",
    "SETTHEORYCLOCK",
]

BERLIN_NUM_KEYS = [
    "19750617",
    "19690930",
    "19891104",
    "19891109",
    "52502501332556",
    # Deepdive extras
    "17061975",
    "30091969",
    "04111989",
    "09111989",
    "523009131932",
    "144114",
]

CORE_KRYPTOS_KEYS = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
]


def _key_to_col_order(key: str) -> list[int]:
    """Convert alphabetic or numeric key to 0-indexed column reading order."""
    return [i for i, _ in sorted(enumerate(key), key=lambda x: (x[1], x[0]))]


def _columnar_perm(n: int, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (dec_perm, enc_perm) where PT[i] = CT[perm[i]] for columnar transposition."""
    w = len(key)
    order = _key_to_col_order(key)
    full_rows, rem = divmod(n, w)
    # Column lengths
    col_lens = [full_rows + (1 if c < rem else 0) for c in range(w)]
    # Standard encryption: write row-by-row, read col-by-col in `order`.
    # So CT position `pos` comes from grid cell (r, c) = PT index `r * w + c`.
    enc_src = np.empty(n, dtype=np.int32)  # CT[pos] = PT[enc_src[pos]]
    pos = 0
    for c in order:
        for r in range(col_lens[c]):
            enc_src[pos] = r * w + c
            pos += 1
    # Decryption: PT[enc_src[pos]] = CT[pos] -> PT[i] = CT[dec_perm[i]]
    dec_perm = np.empty(n, dtype=np.int32)
    dec_perm[enc_src] = np.arange(n, dtype=np.int32)
    return dec_perm, enc_src


def _num_key_to_alpha(num_str: str, one_indexed: bool = False) -> str:
    """Convert digit string to A-Z shift letters (0->A..9->J, or 1->A..9->I,0->J)."""
    if not one_indexed:
        return "".join(STD_ALPHABET[int(d)] for d in num_str)
    return "".join(STD_ALPHABET[(int(d) - 1) % 10] for d in num_str)


def run_section_d() -> dict:
    t0 = time.perf_counter()
    tested = 0

    best_single = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_2stage = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_col_periodic = {"crib": -1, "ioc": 0.0, "desc": "", "pt": ""}

    def upd(target: dict, pt: str, desc: str) -> None:
        matched, _ = check_cribs(pt)
        if matched < target["crib"]:
            return
        ioc = index_of_coincidence(pt)
        if (matched > target["crib"]) or (matched == target["crib"] and ioc > target["ioc"]):
            target.update({"crib": matched, "ioc": ioc, "desc": desc, "pt": pt})

    # Build unified substitution key list: (label, key_str)
    sub_keys: list[tuple[str, str]] = [(kw, kw) for kw in BERLIN_ALPHA_KEYS]
    for nk in BERLIN_NUM_KEYS:
        sub_keys.append((f"{nk}_d0", _num_key_to_alpha(nk, one_indexed=False)))
        sub_keys.append((f"{nk}_d1", _num_key_to_alpha(nk, one_indexed=True)))

    # --- D1: Single-stage Substitution (Vig/Beau/Var/Quag3/Quag4/Autokey) ---
    for label, kw in sub_keys:
        for alpha_name, alpha in ALPHABETS.items():
            upd(best_single, vigenere_decrypt(K4_CIPHERTEXT, kw, alpha), f"Vig({label})/{alpha_name}")
            upd(best_single, beaufort_decrypt(K4_CIPHERTEXT, kw, alpha), f"Beau({label})/{alpha_name}")
            upd(best_single, variant_beaufort_decrypt(K4_CIPHERTEXT, kw, alpha), f"Var({label})/{alpha_name}")
            upd(best_single, autokey_vigenere_decrypt(K4_CIPHERTEXT, kw, alpha, False), f"AutoPT({label})/{alpha_name}")
            upd(best_single, autokey_vigenere_decrypt(K4_CIPHERTEXT, kw, alpha, True), f"AutoCT({label})/{alpha_name}")
            tested += 5

        # Quagmire III with KRYPTOS alphabet & with keyword-keyed alphabet
        upd(best_single, quagmire3_decrypt(K4_CIPHERTEXT, kw, KRYPTOS_ALPHABET, "K"), f"Quag3_K({label})")
        upd(best_single, quagmire3_decrypt(K4_CIPHERTEXT, kw, KRYPTOS_ALPHABET, "A"), f"Quag3_A({label})")
        tested += 2

    # Quagmire III/IV with keyed alphabets built from alphabetic Berlin keywords
    for kw_alpha in BERLIN_ALPHA_KEYS:
        ka = make_keyed_alphabet(kw_alpha)
        ka_idx = {ch: i for i, ch in enumerate(ka)}
        kr_idx = ALPHA_IDX["KRYPTOS"]
        for label, kw in sub_keys:
            # Quag3 using ka
            upd(best_single, quagmire3_decrypt(K4_CIPHERTEXT, kw, ka), f"Quag3[{kw_alpha}]({label})")
            # Quag4: PT=KRYPTOS, CT=ka, key=kw
            k_shifts = [ka_idx[c] for c in kw]
            pt_q4 = "".join(
                KRYPTOS_ALPHABET[(ka_idx[c] - k_shifts[i % len(k_shifts)]) % 26]
                for i, c in enumerate(K4_CIPHERTEXT)
            )
            upd(best_single, pt_q4, f"Quag4[KRYPTOS/{kw_alpha}]({label})")
            tested += 2

    # --- D2: Single-stage Columnar Transposition & Columnar + Periodic (p=1..15) ---
    col_keys_raw = BERLIN_ALPHA_KEYS + BERLIN_NUM_KEYS
    col_perms: list[tuple[str, np.ndarray]] = []
    for ck in col_keys_raw:
        dec_p, enc_p = _columnar_perm(N_K4, ck)
        col_perms.append((f"ColDec({ck})", dec_p))
        col_perms.append((f"ColEnc({ck})", enc_p))

    for cname, perm in col_perms:
        pt = "".join(K4_CIPHERTEXT[int(i)] for i in perm)
        upd(best_single, pt, cname)
        tested += 1

    # Columnar x Periodic (p=1..15, STD/KRYPTOS, Vig/Beau/Var, both orders)
    perm_mat = np.stack([p for _, p in col_perms], axis=0)
    crib_perm_mat = perm_mat[:, CRIB_POS]
    m_col = len(col_perms)

    for alpha_name in ("STD", "KRYPTOS"):
        ct_vals = CT_ARR[alpha_name]
        pt_crib = PT_CRIB_ARR[alpha_name]
        c_crib_all = ct_vals[crib_perm_mat]
        for mode in ("vigenere", "beaufort", "variant"):
            k_all = (
                (c_crib_all - pt_crib[None, :]) % 26 if mode == "vigenere"
                else ((c_crib_all + pt_crib[None, :]) % 26 if mode == "beaufort"
                      else (pt_crib[None, :] - c_crib_all) % 26)
            )
            for p in range(1, 16):
                sc_pt = _score_batch_fixed_buckets(k_all, p)
                sc_ct = _score_batch_dynamic_buckets(k_all, crib_perm_mat, p)
                tested += 2 * m_col
                for sub_on_ct, sc_arr in ((False, sc_pt), (True, sc_ct)):
                    idx_m = int(np.argmax(sc_arr))
                    sc_m = int(sc_arr[idx_m])
                    if sc_m >= best_col_periodic["crib"]:
                        cname, perm = col_perms[idx_m]
                        pt, matched, ioc = _reconstruct_periodic_pt(
                            ct_vals, perm, alpha_name, mode, p, sub_on_ct
                        )
                        order_s = "Sub->Col" if sub_on_ct else "Col->Sub"
                        if (matched > best_col_periodic["crib"]) or (
                            matched == best_col_periodic["crib"] and ioc > best_col_periodic["ioc"]
                        ):
                            best_col_periodic = {
                                "crib": matched,
                                "ioc": ioc,
                                "desc": f"{cname} + {alpha_name}/{mode} p={p} ({order_s})",
                                "pt": pt,
                            }

    # --- D3: 2-Stage Columnar(k1) x Sub(k2) in BOTH orders ---
    # Vectorized crib scoring for speed!
    all_sub_keys = sub_keys + [(k, k) for k in CORE_KRYPTOS_KEYS]
    for alpha_name, alpha in ALPHABETS.items():
        a_idx = ALPHA_IDX[alpha_name]
        ct_vals = CT_ARR[alpha_name]
        pt_crib = PT_CRIB_ARR[alpha_name]

        # Precompute key arrays of length 97 for each sub key
        k_streams = np.stack([
            np.array([a_idx[kw[i % len(kw)]] for i in range(N_K4)], dtype=np.int16)
            for _, kw in all_sub_keys
        ], axis=0)  # (K, 97)
        k_crib = k_streams[:, CRIB_POS]  # (K, 24)
        n_k = len(all_sub_keys)

        for cname, perm in col_perms:
            c_at_crib = ct_vals[perm[CRIB_POS]]  # (24,)
            # Order 1: Trans->Sub (key indexed by PT pos)
            for mode in ("vigenere", "beaufort", "variant"):
                if mode == "vigenere":
                    p_pred = (c_at_crib[None, :] - k_crib) % 26
                elif mode == "beaufort":
                    p_pred = (k_crib - c_at_crib[None, :]) % 26
                else:
                    p_pred = (c_at_crib[None, :] + k_crib) % 26
                sc = (p_pred == pt_crib[None, :]).sum(axis=1)
                tested += n_k
                idx_m = int(np.argmax(sc))
                if int(sc[idx_m]) >= best_2stage["crib"]:
                    kw_label = all_sub_keys[idx_m][0]
                    ks = k_streams[idx_m]
                    c_al = ct_vals[perm]
                    pv = (c_al - ks) % 26 if mode == "vigenere" else (
                        (ks - c_al) % 26 if mode == "beaufort" else (c_al + ks) % 26
                    )
                    pt = "".join(alpha[int(v)] for v in pv)
                    upd(best_2stage, pt, f"{cname} -> {mode}({kw_label})/{alpha_name}")

            # Order 2: Sub->Trans (key indexed by CT pos = perm[CRIB_POS])
            k_ct_crib = k_streams[:, perm[CRIB_POS]]  # (K, 24)
            for mode in ("vigenere", "beaufort", "variant"):
                if mode == "vigenere":
                    p_pred = (c_at_crib[None, :] - k_ct_crib) % 26
                elif mode == "beaufort":
                    p_pred = (k_ct_crib - c_at_crib[None, :]) % 26
                else:
                    p_pred = (c_at_crib[None, :] + k_ct_crib) % 26
                sc = (p_pred == pt_crib[None, :]).sum(axis=1)
                tested += n_k
                idx_m = int(np.argmax(sc))
                if int(sc[idx_m]) >= best_2stage["crib"]:
                    kw_label = all_sub_keys[idx_m][0]
                    ks = k_streams[idx_m][perm]
                    c_al = ct_vals[perm]
                    pv = (c_al - ks) % 26 if mode == "vigenere" else (
                        (ks - c_al) % 26 if mode == "beaufort" else (c_al + ks) % 26
                    )
                    pt = "".join(alpha[int(v)] for v in pv)
                    upd(best_2stage, pt, f"{mode}({kw_label})/{alpha_name} -> {cname}")

    # --- D4: 2-Stage Sub(k1) x Sub(k2) (Berlin x Berlin & Berlin x Kryptos) ---
    for alpha_name, alpha in ALPHABETS.items():
        a_idx = ALPHA_IDX[alpha_name]
        ct_crib = CT_ARR[alpha_name][CRIB_POS]
        pt_crib = PT_CRIB_ARR[alpha_name]
        k_streams = np.stack([
            np.array([a_idx[kw[i % len(kw)]] for i in range(N_K4)], dtype=np.int16)
            for _, kw in all_sub_keys
        ], axis=0)
        k_crib = k_streams[:, CRIB_POS]  # (K, 24)
        n_k = len(all_sub_keys)

        # Vig(k1) then Vig(k2) == Vig(k1+k2); Vig(k1) then Beau(k2) == Beau(k2-k1)
        for i1 in range(n_k):
            k1 = k_crib[i1]
            # (C - k1 - k2) mod 26
            p_vv = (ct_crib[None, :] - k1[None, :] - k_crib) % 26
            sc_vv = (p_vv == pt_crib[None, :]).sum(axis=1)
            # (k2 - (C - k1)) mod 26 = (k2 + k1 - C) mod 26
            p_vb = (k_crib + k1[None, :] - ct_crib[None, :]) % 26
            sc_vb = (p_vb == pt_crib[None, :]).sum(axis=1)
            tested += 2 * n_k
            for tag, sc_arr in (("Vig+Vig", sc_vv), ("Vig+Beau", sc_vb)):
                i2 = int(np.argmax(sc_arr))
                if int(sc_arr[i2]) >= best_2stage["crib"]:
                    ks1, ks2 = k_streams[i1], k_streams[i2]
                    cv = CT_ARR[alpha_name]
                    pv = (cv - ks1 - ks2) % 26 if tag == "Vig+Vig" else (ks2 + ks1 - cv) % 26
                    pt = "".join(alpha[int(v)] for v in pv)
                    upd(
                        best_2stage,
                        pt,
                        f"{tag}({all_sub_keys[i1][0]},{all_sub_keys[i2][0]})/{alpha_name}",
                    )

    elapsed = time.perf_counter() - t0
    return {
        "name": "D. Historical Berlin Clock Keywords, Dates & Coordinates",
        "tested": tested,
        "single": best_single,
        "two_stage": best_2stage,
        "col_periodic": best_col_periodic,
        "elapsed": elapsed,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Experiment H22: Mengenlehreuhr (Berlin Clock) Structural Cryptanalysis")
    print("=" * 78)
    print(f"K4 length={N_K4} (4*24+1), baseline IoC={index_of_coincidence(K4_CIPHERTEXT):.4f}")
    print(f"24-lamp color mask: {COLOR_PATTERN_24} (R=11, Y=13)")
    print()

    res_a = run_section_a()
    print(f"[{res_a['name']}] ({res_a['elapsed']:.2f}s)")
    print(f"  Unique permutations: {res_a['unique_perms']:,} | Total tested: {res_a['tested']:,}")
    print(f"  Best (p<=7 constrained): crib={res_a['best_low_p']['crib']}/24, IoC={res_a['best_low_p']['ioc']:.4f} | {res_a['best_low_p']['desc']}")
    print(f"  Best (p=1..15 overall):  crib={res_a['crib_best']}/24, IoC={res_a['ioc']:.4f} | {res_a['best_desc']}")
    print(f"  By period (crib, IoC): {res_a['by_period']}")
    print()

    res_b = run_section_b()
    print(f"[{res_b['name']}] ({res_b['elapsed']:.2f}s)")
    print(f"  Total tested: {res_b['tested']:,}")
    print(f"  Best channel-only IoC: phi={res_b['channel_ioc_best']['phi']} IoC_R={res_b['channel_ioc_best']['ioc_r']:.4f}, IoC_Y={res_b['channel_ioc_best']['ioc_y']:.4f}")
    print(f"  B1 Binary shift (+a/+b): crib={res_b['b1_binary']['crib']}/24, IoC={res_b['b1_binary']['ioc']:.4f} | {res_b['b1_binary']['desc']}")
    print(f"  B2 Dual-ch periodic (p<=5):  crib={res_b['b2_periodic_low']['crib']}/24, IoC={res_b['b2_periodic_low']['ioc']:.4f} | {res_b['b2_periodic_low']['desc']}")
    print(f"  B2 Dual-ch periodic (p<=12): crib={res_b['b2_periodic_all']['crib']}/24, IoC={res_b['b2_periodic_all']['ioc']:.4f} | {res_b['b2_periodic_all']['desc']}")
    print(f"  B3 All 2,882 Clock States:   crib={res_b['b3_clock_states']['crib']}/24, IoC={res_b['b3_clock_states']['ioc']:.4f} | {res_b['b3_clock_states']['desc']}")
    print()

    res_c = run_section_c()
    print(f"[{res_c['name']}] ({res_c['elapsed']:.2f}s)")
    print(f"  Total tested: {res_c['tested']:,}")
    print(f"  Shared p (p<=6):  crib={res_c['shared_low']['crib']}/24, IoC={res_c['shared_low']['ioc']:.4f} | {res_c['shared_low']['desc']}")
    print(f"  Shared p (p<=12): crib={res_c['shared_all']['crib']}/24, IoC={res_c['shared_all']['ioc']:.4f} | {res_c['shared_all']['desc']}")
    print(f"  Indep (p<=6):     crib={res_c['indep_low']['crib']}/24, IoC={res_c['indep_low']['ioc']:.4f} | {res_c['indep_low']['desc']}")
    print(f"  Indep (p<=12):    crib={res_c['indep_all']['crib']}/24, IoC={res_c['indep_all']['ioc']:.4f} | {res_c['indep_all']['desc']}")
    print(f"  Polybius Bifid:   crib={res_c['bifid']['crib']}/24, IoC={res_c['bifid']['ioc']:.4f} | {res_c['bifid']['desc']}")
    print()

    res_d = run_section_d()
    print(f"[{res_d['name']}] ({res_d['elapsed']:.2f}s)")
    print(f"  Total tested: {res_d['tested']:,}")
    print(f"  D1 Single-stage:     crib={res_d['single']['crib']}/24, IoC={res_d['single']['ioc']:.4f} | {res_d['single']['desc']}")
    print(f"  D2 Col + Periodic:   crib={res_d['col_periodic']['crib']}/24, IoC={res_d['col_periodic']['ioc']:.4f} | {res_d['col_periodic']['desc']}")
    print(f"  D3/D4 2-Stage Keys:  crib={res_d['two_stage']['crib']}/24, IoC={res_d['two_stage']['ioc']:.4f} | {res_d['two_stage']['desc']}")
    print()

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"] + res_d["tested"]
    total_elapsed = time.perf_counter() - t_start
    print("=" * 78)
    print(f"TOTAL TESTED: {total_tested:,} | TOTAL TIME: {total_elapsed:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
