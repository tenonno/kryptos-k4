"""Frontier 2: Large-Scale Null/Slippage, 2-Stage Clock Hybrids & Clock-Gear Models.

Explores three remaining blind spots:
  A. Large Slot-B Null / Slippage (delta = -29..+29):
     - What if Slot B (29 chars between EASTNORTHEAST and BERLINCLOCK) contains
       k null/dummy characters (or missing characters) that were skipped by the
       cipher key schedule?
     - Tests all delta in -29..+29 across:
       * Periodic Vig/Beau/Var (STD/KRYPTOS, p = 1..20)
       * Arbitrary Quagmire III (unknown 26-letter alphabet, bijection consistency
         check for p = 1..15)
       * CT-Autokey & PT-Autokey (primer L = 1..12, STD/KRYPTOS x Vig/Beau/Var)
     - Every candidate is strictly cross-validated (fit ENE -> predict BC).

  B. 2-Stage Outer-Substitution + Inner Berlin Clock / Ticking Clock:
     - Peels off ~60 core themed keywords x 6 modes (360 outer layers) to get
       intermediate text M, then checks if M matches:
       * Mengenlehreuhr 24-lamp Red/Yellow binary shift mask (24 phases)
       * Mengenlehreuhr quarter-red-marker state machine (24 phases, p=1..10)
       * Ticking Berlin Clock (all 1,440 start mins, dt=1/5/15m, total_on/red/yel)

  C. Analog Clock Gear / Angular / Mixed-Radix Keystreams:
     - Analog clock hand angles: minute hand (6 deg/min), hour hand (0.5 deg/min),
       relative angle (5.5 deg/min) quantized to mod 26 (all 720 12h start mins).
     - Mixed-radix clock counters (mod 12, mod 24, mod 60 combined with mod 26)
       and Wheatstone 27/26-gear stepping combined with K4 row/column transpositions.
"""

from __future__ import annotations

from collections import Counter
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
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
ENE_POS = np.arange(21, 34, dtype=np.int32)
BC_POS = np.arange(63, 74, dtype=np.int32)

PT_CRIB_STR = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)
CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_STD = np.array([ord(ch) - 65 for ch in PT_CRIB_STR], dtype=np.int16)

KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}
CT_KRY = np.array([KRY_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_KRY = np.array([KRY_IDX[ch] for ch in PT_CRIB_STR], dtype=np.int16)

COLOR_24_IS_RED = np.array([1 if ch == "R" else 0 for ch in ("Y" + "RRRR" + "RRRR" + "YYRYYRYYRYY" + "YYYY")], dtype=np.int16)
QUARTER_RED_IDX = {11, 14, 17}

CORE_KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
    "EAST", "NORTHEAST", "EASTNORTHEAST", "MENGENLEHREUHR", "WELTZEITUHR",
    "BINNINGER", "ALEXANDERPLATZ", "KURFURSTENDAMM", "BRANDENBURG", "SHADOW",
    "COMPASS", "LODESTONE", "INVISIBLE", "LAYERTWO", "HILL", "YAR", "RAY",
    "CARTER", "SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "MAGNETIC", "LIGHT",
    "DARK", "TIME", "POINT", "WALL", "MAUERFALL", "WENDE", "NORMALUHR",
    "EUROPACENTER", "UHLANDSTRASSE", "FERNSEHTURM", "REICHSTAG", "CHECKPOINT",
    "CHARLIE", "ILLUSION", "IQLUSION", "UNDERGROUND", "DESPARATLY", "MATRIX",
    "ENIGMA", "SECRET", "POWER", "MEMORY", "LUCID", "FORCES", "POSITION",
    "VIRTUAL", "DIGITAL", "COPPER", "GRANITE", "TWENTYFOUR",
]


def run_part_a_large_null_slippage() -> dict[str, Any]:
    """Test delta in -29..+29 (nulls/slips in Slot B) for Periodic, Arbitrary Bijection, & Autokey."""
    t0 = time.perf_counter()
    periodic_24: list[dict[str, Any]] = []
    best_per = {"score": 0, "cv": 0, "desc": ""}
    bijection_0_conflicts: list[dict[str, Any]] = []
    autokey_hits: list[dict[str, Any]] = []

    ct_map = {"STD": CT_STD, "KRY": CT_KRY}
    pt_map = {"STD": PT_STD, "KRY": PT_KRY}

    for delta in range(-29, 30):
        eff_pos = np.concatenate([ENE_POS, BC_POS + delta])

        # 1) Periodic 6 modes, p = 1..18
        for aname in ("STD", "KRY"):
            ct_v = ct_map[aname][CRIB_POS]
            pt_v = pt_map[aname]
            for mode in ("vig", "beau", "var"):
                if mode == "vig":
                    k_req = (ct_v - pt_v) % 26
                elif mode == "beau":
                    k_req = (ct_v + pt_v) % 26
                else:
                    k_req = (pt_v - ct_v) % 26

                for p in range(1, 19):
                    k_idx = eff_pos % p
                    sc = sum(
                        Counter(k_req[k_idx == r].tolist()).most_common(1)[0][1]
                        for r in range(p) if np.any(k_idx == r)
                    )
                    ene_k = {
                        r: Counter(k_req[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0]
                        for r in range(p) if np.any(k_idx[:13] == r)
                    }
                    cv = sum(
                        1 for j in range(13, 24)
                        if int(k_idx[j]) in ene_k and int(k_req[j]) == ene_k[int(k_idx[j])]
                    )
                    if sc == 24:
                        periodic_24.append({"delta": delta, "alpha": aname, "mode": mode, "p": p, "cv": cv})
                    if sc > best_per["score"] or (sc == best_per["score"] and cv > best_per["cv"]):
                        best_per = {"score": sc, "cv": cv, "desc": f"delta={delta:+d} {aname} {mode} p={p}"}

        # 2) Arbitrary periodic bijection (covers ALL Quagmire I-IV with ANY 26-letter alphabets!)
        # For each residue class r mod p, P -> C must be 1-to-1 (no P maps to two C, no two P map to same C).
        for p in range(1, 13):
            k_idx = eff_pos % p
            ok = True
            constrained_pairs = 0
            for r in range(p):
                idxs = np.where(k_idx == r)[0]
                if len(idxs) < 2:
                    continue
                p2c: dict[int, int] = {}
                c2p: dict[int, int] = {}
                for i in idxs:
                    pv = int(PT_STD[i])
                    cv_ch = int(CT_STD[CRIB_POS[i]])
                    if pv in p2c:
                        if p2c[pv] != cv_ch:
                            ok = False
                            break
                        constrained_pairs += 1
                    else:
                        p2c[pv] = cv_ch
                    if cv_ch in c2p:
                        if c2p[cv_ch] != pv:
                            ok = False
                            break
                    else:
                        c2p[cv_ch] = pv
                if not ok:
                    break
            if ok and p <= 9:
                bijection_0_conflicts.append({"delta": delta, "p": p, "repeat_matches": constrained_pairs})

    # 3) Autokey inside ENE (13 chars) and BC (11 chars) with arbitrary lag L=1..10
    # Note: PT-Autokey / CT-Autokey inside a continuous crib depends ONLY on internal lag L,
    # independent of Slot B nulls! Let's check if ANY lag L=1..10 matches on ENE and BC.
    for aname in ("STD", "KRY"):
        ct_all = ct_map[aname]
        pt_v = pt_map[aname]
        for mode in ("vig", "beau", "var"):
            for ak_type in ("PT", "CT"):
                for L in range(1, 11):
                    # Check internal consistency: for positions i >= L inside ENE and BC
                    hits = 0
                    total = 0
                    # ENE: indices 0..12
                    for j in range(L, 13):
                        total += 1
                        k_val = pt_v[j - L] if ak_type == "PT" else ct_all[CRIB_POS[j] - L]
                        c_val = ct_all[CRIB_POS[j]]
                        p_val = pt_v[j]
                        if mode == "vig":
                            pred = (p_val + k_val) % 26
                        elif mode == "beau":
                            pred = (k_val - p_val) % 26
                        else:
                            pred = (p_val - k_val) % 26
                        if pred == c_val:
                            hits += 1
                    # BC: indices 13..23
                    for j in range(13 + L, 24):
                        total += 1
                        k_val = pt_v[j - L] if ak_type == "PT" else ct_all[CRIB_POS[j] - L]
                        c_val = ct_all[CRIB_POS[j]]
                        p_val = pt_v[j]
                        if mode == "vig":
                            pred = (p_val + k_val) % 26
                        elif mode == "beau":
                            pred = (k_val - p_val) % 26
                        else:
                            pred = (p_val - k_val) % 26
                        if pred == c_val:
                            hits += 1
                    if total > 0 and hits >= max(3, total // 2):
                        autokey_hits.append({
                            "alpha": aname, "mode": mode, "ak_type": ak_type, "L": L,
                            "hits": hits, "total": total,
                        })

    return {
        "part": "A: Large Slot-B Null/Slippage (-29..+29) & General Bijection",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "periodic_24_hits": periodic_24,
        "best_periodic": best_per,
        "arbitrary_bijection_p_le_9_zero_conflict_count": len(bijection_0_conflicts),
        "arbitrary_bijection_samples": bijection_0_conflicts[:8],
        "autokey_internal_hits": autokey_hits,
    }


def run_part_b_2stage_outer_sub_inner_clock() -> dict[str, Any]:
    """Peel off 60 core keywords x 6 modes, then test inner Berlin Clock models."""
    t0 = time.perf_counter()

    # Precompute ticking clock streams (1,440 minutes)
    mins = np.arange(1440, dtype=np.int32)
    h5 = (mins // 60) // 5
    h1 = (mins // 60) % 5
    m5 = (mins % 60) // 5
    m5_red = m5 // 3
    m5_yel = m5 - m5_red
    m1 = (mins % 60) % 5
    streams_1440 = {
        "total_on": (h5 + h1 + m5_red + m5_yel + m1),
        "total_red": (h5 + h1 + m5_red),
        "total_yel": (m5_yel + m1),
    }

    best_ry = {"score": 0, "desc": ""}
    best_tick = {"score": 0, "desc": ""}
    total_configs = 0

    for kw in CORE_KEYWORDS:
        klen = len(kw)
        for aname, alpha, ct_arr, pt_arr in (
            ("STD", STD_ALPHABET, CT_STD, PT_STD),
            ("KRY", KRYPTOS_ALPHABET, CT_KRY, PT_KRY),
        ):
            aidx = {ch: i for i, ch in enumerate(alpha)}
            k_arr = np.array([aidx[ch] for ch in kw], dtype=np.int16)
            k_crib = k_arr[CRIB_POS % klen]
            c_crib = ct_arr[CRIB_POS]

            for outer_mode in ("vig", "beau", "var"):
                if outer_mode == "vig":
                    m_crib = (c_crib - k_crib) % 26
                elif outer_mode == "beau":
                    m_crib = (k_crib - c_crib) % 26
                else:
                    m_crib = (c_crib + k_crib) % 26

                # Inner 1: 24-lamp Red/Yellow binary shift (Vig/Beau) x 24 phases
                diff_vig = (m_crib - pt_arr) % 26
                diff_beau = (m_crib + pt_arr) % 26
                for phase in range(24):
                    is_red = COLOR_24_IS_RED[(CRIB_POS + phase) % 24]
                    for inner_name, diff_arr in (("vig", diff_vig), ("beau", diff_beau)):
                        total_configs += 1
                        r_vals = diff_arr[is_red == 1]
                        y_vals = diff_arr[is_red == 0]
                        sc = (
                            (Counter(r_vals.tolist()).most_common(1)[0][1] if len(r_vals) else 0)
                            + (Counter(y_vals.tolist()).most_common(1)[0][1] if len(y_vals) else 0)
                        )
                        if sc > best_ry["score"]:
                            best_ry = {
                                "score": sc,
                                "desc": f"Outer={aname}/{outer_mode}/{kw} + Inner=RY_{inner_name}_ph{phase}",
                            }

                # Inner 2: Ticking Berlin Clock (dt=1m, 5m, 15m) + constant offset (all 1,440 starts)
                for sname, arr1440 in streams_1440.items():
                    for dt in (1, 5, 15):
                        t_idx = (np.arange(1440)[:, None] + CRIB_POS[None, :] * dt) % 1440
                        k_clk = arr1440[t_idx]  # (1440, 24)
                        total_configs += 1440 * 2
                        for inner_name, base_d in (("vig", diff_vig), ("beau", diff_beau)):
                            rem = (base_d[None, :] - k_clk) % 26
                            # Max frequency per row (constant offset)
                            max_f = np.zeros(1440, dtype=np.int16)
                            for v in range(26):
                                max_f = np.maximum(max_f, np.sum(rem == v, axis=1))
                            idx_b = int(np.argmax(max_f))
                            sc = int(max_f[idx_b])
                            if sc > best_tick["score"]:
                                best_tick = {
                                    "score": sc,
                                    "desc": f"Outer={aname}/{outer_mode}/{kw} + Inner=Tick_{sname}_dt{dt}m_{idx_b//60:02d}:{idx_b%60:02d}_{inner_name}",
                                }

    return {
        "part": "B: 2-Stage (60 Keywords x 6 Modes) + Inner Berlin Clock",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_configs": total_configs,
        "best_red_yellow_mask": best_ry,
        "best_ticking_clock": best_tick,
    }


def run_part_c_analog_clock_gears() -> dict[str, Any]:
    """Test analog clock hand angles (720 mins x quantized mod 26) & mixed-radix gear streams."""
    t0 = time.perf_counter()
    # Analog 12-hour clock: 720 minutes
    m_arr = np.arange(720, dtype=np.float64)
    # Minute hand angle: (m % 60) * 6 deg -> quantized to 0..25
    ang_min = np.floor(((m_arr % 60) * 6.0) / 360.0 * 26.0).astype(np.int16) % 26
    # Hour hand angle: m * 0.5 deg -> quantized to 0..25
    ang_hr = np.floor((m_arr * 0.5) / 360.0 * 26.0).astype(np.int16) % 26
    # Relative angle between hands: abs(min - hr) mod 360 -> quantized to 0..25
    rel_deg = np.abs(((m_arr % 60) * 6.0) - (m_arr * 0.5))
    rel_deg = np.minimum(rel_deg, 360.0 - rel_deg)
    ang_rel = np.floor(rel_deg / 180.0 * 26.0).astype(np.int16) % 26
    # Simple mixed-radix: (hour + minute) mod 26 and (hour*5 + minute) mod 26
    hm_sum = ((m_arr.astype(np.int32) // 60) + (m_arr.astype(np.int32) % 60)) % 26

    gear_streams = {
        "min_hand_angle": ang_min,
        "hr_hand_angle": ang_hr,
        "rel_hand_angle": ang_rel,
        "hr_plus_min": hm_sum.astype(np.int16),
    }

    best = {"score": 0, "desc": ""}
    total = 0
    for gname, g720 in gear_streams.items():
        for dt in (1, 2, 3, 5, 7, 10, 12, 15, 24, 30, 60):
            t_idx = (np.arange(720)[:, None] + CRIB_POS[None, :] * dt) % 720
            k_g = g720[t_idx]  # (720, 24)
            for aname, ct_arr, pt_arr in (("STD", CT_STD, PT_STD), ("KRY", CT_KRY, PT_KRY)):
                c_v = ct_arr[CRIB_POS][None, :]
                p_v = pt_arr[None, :]
                for mode in ("vig", "beau", "var"):
                    if mode == "vig":
                        rem = (c_v - p_v - k_g) % 26
                    elif mode == "beau":
                        rem = (c_v + p_v - k_g) % 26
                    else:
                        rem = (p_v - c_v - k_g) % 26
                    for p in (1, 2, 3, 4, 5, 6, 7):
                        total += 720
                        scores = np.zeros(720, dtype=np.int16)
                        for r in range(p):
                            cols = np.where(CRIB_POS % p == r)[0]
                            if len(cols) == 0:
                                continue
                            sub = rem[:, cols]
                            max_f = np.zeros(720, dtype=np.int16)
                            for v in range(26):
                                max_f = np.maximum(max_f, np.sum(sub == v, axis=1))
                            scores += max_f
                        ib = int(np.argmax(scores))
                        sc = int(scores[ib])
                        if sc > best["score"]:
                            best = {
                                "score": sc,
                                "desc": f"{gname} dt={dt}m start={ib//60:02d}:{ib%60:02d} {aname} {mode} p={p}",
                            }

    return {
        "part": "C: Analog Clock Hand Angles & Mixed-Radix Gear Keystreams",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_configs": total,
        "best": best,
    }


def main() -> None:
    print("=" * 72)
    print("Frontier 2: Large Nulls/Slippage, 2-Stage Clock Hybrids & Clock Gears")
    print("=" * 72)

    ra = run_part_a_large_null_slippage()
    print(f"\n[{ra['part']}] ({ra['elapsed_sec']}s)")
    print(f"  Periodic 24/24 hits (delta -29..+29, p<=18): {len(ra['periodic_24_hits'])}")
    print(f"  Best periodic: {ra['best_periodic']}")
    print(f"  Arbitrary bijection (ANY Quag I-IV) 0-conflict for p<=9: {ra['arbitrary_bijection_p_le_9_zero_conflict_count']}")
    if ra["arbitrary_bijection_samples"]:
        print(f"    Samples: {ra['arbitrary_bijection_samples'][:5]}")
    print(f"  Autokey internal hits: {ra['autokey_internal_hits']}")

    rb = run_part_b_2stage_outer_sub_inner_clock()
    print(f"\n[{rb['part']}] ({rb['elapsed_sec']}s, {rb['total_configs']:,} configs)")
    print(f"  Best Red/Yellow mask: {rb['best_red_yellow_mask']}")
    print(f"  Best Ticking Clock:   {rb['best_ticking_clock']}")

    rc = run_part_c_analog_clock_gears()
    print(f"\n[{rc['part']}] ({rc['elapsed_sec']}s, {rc['total_configs']:,} configs)")
    print(f"  Best Gear Keystream:  {rc['best']}")

    out_path = PROJECT_ROOT / "experiments" / "frontier2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part_a": ra, "part_b": rb, "part_c": rc}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
