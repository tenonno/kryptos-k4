"""Experiment H85: 12-Hour Analog Clock (13 Letters x 2 Rings) Cryptanalysis of K4.

Models the 26-letter alphabet as a 2-ring, 13-position analog clock dial
(inner ring 0..12, outer ring 13..25) over both STD and KRYPTOS alphabets:

  Part A: Two-Hand (Hour + Minute) Angular Shift Models
    - A1: Additive/subtractive two-hand shifts (h_hand +/- m_hand) mod 13 or mod 26,
          with minute step dm in 1..25 every step_m in {1,2,3,5} chars and hour step
          dh in 0..25 every H in {5,12,13,60} chars, across all initial offsets s0 in 0..25.
    - A2: Two-hand AM/PM ring-swap (+13) on hand alignment or hand crossing/overtake
          on the 13-position dial across ALL (h0, m0, dm, dh) in 13x13x12x12.

  Part B: Half-Turn (+13 / ROT13) Ring-Swap + 13-Position Dial Rotation (Z_2 x Z_13)
    - Represents each letter as (ring in {0,1}, pos in 0..12).
    - B1: Periodic pos shift mod 13 (p_pos = 1..13) x Periodic ring flip mod 2 (p_ring = 1..12)
          plus every-k ring flip (k = 1..12) and clock-hand ring flip (H in {5,6,12,13,24,30,60}).
    - B2: Progressive pos shift mod 13 (k0 + (i // step) * dk) x Periodic/every-k/wraparound ring flips.
    - B3: Autokey ring flip (PT-autokey & CT-autokey, lag = 1..13) x Periodic/progressive pos shift.

  Part C: 12-Hour / 13-Column Clockwise Spiral & Dial-Spoke Transpositions
          (97 = 8x12 + 1 and 97 = 7x13 + 6) x Periodic Polyalphabetic (p = 1..12)
    - Rectangular CW/CCW spirals (4 corners, inward/outward, ragged/head/tail extra chars).
    - 12-spoke and 13-spoke radial/concentric dial transpositions (all start hours,
      coprime spoke steps, inward/outward/boustrophedon spokes, CW/CCW rings).
    - Tested in both composition orders (Sub-then-Trans and Trans-then-Sub),
      across STD & KRYPTOS x Vig / Beau / Var x periods p = 1..12.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np

# Ensure workspace root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    periodic_ioc,
)

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # len 24
ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vig", "beau", "var")


@dataclass
class Hit:
    score: int
    ioc: float
    chi2: float
    desc: str
    plaintext: str


def encode_text(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int32)


def decode_arr(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(x) % 26] for x in arr)


def required_key_mod26(ct_arr: np.ndarray, pt_arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct_arr - pt_arr) % 26
    if mode == "beau":
        return (ct_arr + pt_arr) % 26
    if mode == "var":
        return (pt_arr - ct_arr) % 26
    raise ValueError(mode)


def decrypt_mod26(ct_arr: np.ndarray, key_stream: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct_arr - key_stream) % 26
    if mode == "beau":
        return (key_stream - ct_arr) % 26
    if mode == "var":
        return (ct_arr + key_stream) % 26
    raise ValueError(mode)


def encrypt_mod26(pt_arr: np.ndarray, key_stream: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (pt_arr + key_stream) % 26
    if mode == "beau":
        return (key_stream - pt_arr) % 26
    if mode == "var":
        return (pt_arr - key_stream) % 26
    raise ValueError(mode)


def required_pos_mod13(c_pos: np.ndarray, p_pos: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c_pos - p_pos) % 13
    if mode == "beau":
        return (c_pos + p_pos) % 13
    if mode == "var":
        return (p_pos - c_pos) % 13
    raise ValueError(mode)


def decrypt_z2x13(
    ct_arr: np.ndarray, k_ring: np.ndarray, k_pos: np.ndarray, mode: str
) -> np.ndarray:
    c_ring = ct_arr // 13
    c_pos = ct_arr % 13
    p_ring = c_ring ^ (k_ring & 1)
    if mode == "vig":
        p_pos = (c_pos - k_pos) % 13
    elif mode == "beau":
        p_pos = (k_pos - c_pos) % 13
    elif mode == "var":
        p_pos = (c_pos + k_pos) % 13
    else:
        raise ValueError(mode)
    return p_ring * 13 + p_pos


def encrypt_z2x13(
    pt_arr: np.ndarray, k_ring: np.ndarray, k_pos: np.ndarray, mode: str
) -> np.ndarray:
    p_ring = pt_arr // 13
    p_pos = pt_arr % 13
    c_ring = p_ring ^ (k_ring & 1)
    if mode == "vig":
        c_pos = (p_pos + k_pos) % 13
    elif mode == "beau":
        c_pos = (k_pos - p_pos) % 13
    elif mode == "var":
        c_pos = (p_pos - k_pos) % 13
    else:
        raise ValueError(mode)
    return c_ring * 13 + c_pos


def precompute_crib_targets(ciphertext: str, crib_chars: dict[int, str]):
    """Precompute CT arrays and required key arrays at CRIB_POS for all 6 (alpha, mode)."""
    crib_pos = np.array(sorted(crib_chars.keys()), dtype=np.int32)
    targets = []
    for alpha_name, alpha in ALPHABETS.items():
        ct_arr = encode_text(ciphertext, alpha)
        pt_crib = np.array([alpha.index(crib_chars[int(i)]) for i in crib_pos], dtype=np.int32)
        ct_crib = ct_arr[crib_pos]
        for mode in MODES:
            k_req26 = required_key_mod26(ct_crib, pt_crib, mode)
            k_ring_req = (ct_crib // 13) ^ (pt_crib // 13)
            k_pos_req = required_pos_mod13(ct_crib % 13, pt_crib % 13, mode)
            targets.append(
                {
                    "alpha_name": alpha_name,
                    "alpha": alpha,
                    "mode": mode,
                    "ct_arr": ct_arr,
                    "ct_crib": ct_crib,
                    "pt_crib": pt_crib,
                    "k_req26": k_req26,
                    "k_ring_req": k_ring_req,
                    "k_pos_req": k_pos_req,
                }
            )
    return crib_pos, targets


def max_mode_count_rows(arr: np.ndarray, num_vals: int = 26) -> tuple[np.ndarray, np.ndarray]:
    """For 2D int array (M, L) with values in 0..num_vals-1, return (max_count, best_val) per row."""
    m = arr.shape[0]
    counts = np.zeros((m, num_vals), dtype=np.int16)
    row_idx = np.arange(m)[:, None]
    np.add.at(counts, (row_idx, arr), 1)
    best_val = np.argmax(counts, axis=1)
    best_cnt = counts[np.arange(m), best_val]
    return best_cnt, best_val


# =============================================================================
# PART A: Two-Hand (Hour + Minute) Angular Shift Models
# =============================================================================

def run_part_a(ciphertext: str, crib_chars: dict[int, str]) -> dict:
    crib_pos, targets = precompute_crib_targets(ciphertext, crib_chars)
    pos_all = np.arange(len(ciphertext), dtype=np.int32)
    tested = 0
    best_crib = Hit(0, 0.0, 1e9, "", "")
    best_ioc = Hit(0, 0.0, 1e9, "", "")
    top_hits: list[Hit] = []

    def record(score: int, pt: str, desc: str):
        nonlocal best_crib, best_ioc
        ioc = index_of_coincidence(pt)
        chi2 = chi_squared_english(pt)
        h = Hit(score, ioc, chi2, desc, pt)
        if score > best_crib.score or (score == best_crib.score and ioc > best_crib.ioc):
            best_crib = h
        if ioc > best_ioc.ioc:
            best_ioc = h
        if score >= 8 or ioc >= 0.060:
            top_hits.append(h)

    # --- A1: Additive/Subtractive Two-Hand Shift ---
    # S(i) = (s0 + (i // H)*dh +/- (i // step_m)*dm) mod M  (M in {13, 26})
    dm_vals = np.arange(1, 26, dtype=np.int32)
    dh_vals = np.arange(0, 26, dtype=np.int32)
    dm_grid, dh_grid = np.meshgrid(dm_vals, dh_vals, indexing="ij")
    dm_flat = dm_grid.ravel()  # 650
    dh_flat = dh_grid.ravel()  # 650

    for H in (5, 12, 13, 60):
        h_ticks_crib = (crib_pos // H)[None, :]  # (1, 24)
        for step_m in (1, 2, 3, 5):
            m_ticks_crib = (crib_pos // step_m)[None, :]
            for sign_name, sign in (("+", 1), ("-", -1)):
                raw_base = dh_flat[:, None] * h_ticks_crib + sign * dm_flat[:, None] * m_ticks_crib
                for mod_m in (26, 13):
                    base_crib = raw_base % mod_m  # (650, 24)
                    for t in targets:
                        diff = (t["k_req26"][None, :] - base_crib) % 26
                        cnts, best_s0 = max_mode_count_rows(diff, 26)
                        tested += len(dm_flat) * 26  # all s0 in 0..25 evaluated simultaneously
                        max_idx = int(np.argmax(cnts))
                        max_cnt = int(cnts[max_idx])
                        if max_cnt >= max(best_crib.score, 6):
                            # Check all rows reaching >= max(best_crib.score, 7)
                            cand_rows = np.where(cnts >= max(max_cnt - 1, 7))[0]
                            if max_idx not in cand_rows:
                                cand_rows = np.append(cand_rows, max_idx)
                            for r in cand_rows[:5]:
                                dm = int(dm_flat[r])
                                dh = int(dh_flat[r])
                                s0 = int(best_s0[r])
                                ks = (s0 + ((pos_all // H) * dh + sign * (pos_all // step_m) * dm) % mod_m) % 26
                                pt = decode_arr(decrypt_mod26(t["ct_arr"], ks, t["mode"]), t["alpha"])
                                desc = (
                                    f"A1:{t['alpha_name']}/{t['mode']} mod={mod_m} H={H} "
                                    f"step_m={step_m} sign={sign_name} s0={s0} dm={dm} dh={dh}"
                                )
                                record(int(cnts[r]), pt, desc)

    # --- A2: Two-Hand AM/PM Ring-Swap (+13) on Alignment or Crossing (mod 13 dial) ---
    # Exhaustive over ALL (h0, m0, dm, dh) in 13 x 13 x 12 x 12 = 24,336 per H!
    h0_arr, m0_arr, dm_arr, dh_arr = np.meshgrid(
        np.arange(13, dtype=np.int16),
        np.arange(13, dtype=np.int16),
        np.arange(1, 13, dtype=np.int16),
        np.arange(1, 13, dtype=np.int16),
        indexing="ij",
    )
    h0_f = h0_arr.ravel()[:, None]  # (24336, 1)
    m0_f = m0_arr.ravel()[:, None]
    dm_f = dm_arr.ravel()[:, None]
    dh_f = dh_arr.ravel()[:, None]
    n_cfg = h0_f.shape[0]
    k_req_stack = np.stack([t["k_req26"] for t in targets], axis=0)  # (6, 24)

    for H in (5, 12, 13, 60):
        h_ticks = (pos_all // H)[None, :].astype(np.int16)  # (1, 97)
        m_ticks = pos_all[None, :].astype(np.int16)

        m_unwrapped = m0_f + m_ticks * dm_f  # (24336, 97)
        h_unwrapped = h0_f + h_ticks * dh_f
        m_hand = m_unwrapped % 13
        h_hand = h_unwrapped % 13

        # Rule 1: align_toggle (ring flips each time m_hand == h_hand)
        align_ring = (np.cumsum(m_hand == h_hand, axis=1) & 1)[:, crib_pos]
        # Rule 2: cross_toggle (ring flips each time relative angle (m_unwrapped - h_unwrapped) crosses a multiple of 13)
        rel_unwrapped = m_unwrapped - h_unwrapped
        cross_ring = ((np.floor_divide(rel_unwrapped, 13) - np.floor_divide(rel_unwrapped[:, :1], 13)) & 1)[:, crib_pos]

        m_c = m_hand[:, crib_pos]
        h_c = h_hand[:, crib_pos]

        for rule_name, ring_c in (("align", align_ring), ("cross", cross_ring)):
            for sign_name, sign in (("+", 1), ("-", -1)):
                shift_c = ((h_c + sign * m_c) % 13 + 13 * ring_c).astype(np.int16)  # (24336, 24)
                for ti, t in enumerate(targets):
                    matches = np.sum(shift_c == k_req_stack[ti][None, :], axis=1)
                    tested += n_cfg
                    max_cnt = int(np.max(matches))
                    if max_cnt >= max(best_crib.score, 7):
                        cand_rows = np.where(matches == max_cnt)[0][:20]
                        for row_i in cand_rows:
                            row_i = int(row_i)
                            h0 = int(h0_f[row_i, 0])
                            m0 = int(m0_f[row_i, 0])
                            dm = int(dm_f[row_i, 0])
                            dh = int(dh_f[row_i, 0])
                            # Reconstruct full 97-char key stream
                            mu = m0 + pos_all * dm
                            hu = h0 + (pos_all // H) * dh
                            mh = mu % 13
                            hh = hu % 13
                            if rule_name == "align":
                                rf = np.cumsum(mh == hh) & 1
                            else:
                                ru = mu - hu
                                rf = ((ru // 13) - (ru[0] // 13)) & 1
                            ks = ((hh + sign * mh) % 13 + 13 * rf) % 26
                            pt = decode_arr(decrypt_mod26(t["ct_arr"], ks, t["mode"]), t["alpha"])
                            desc = (
                                f"A2:{t['alpha_name']}/{t['mode']} rule={rule_name} H={H} "
                                f"sign={sign_name} h0={h0} m0={m0} dm={dm} dh={dh}"
                            )
                            record(max_cnt, pt, desc)

    return {
        "tested": tested,
        "best_crib": best_crib,
        "best_ioc": best_ioc,
        "top_hits": sorted(top_hits, key=lambda h: (-h.score, -h.ioc))[:5],
    }


# =============================================================================
# PART B: Half-Turn (+13 / ROT13) Ring-Swap + 13-Position Dial Rotation
# =============================================================================

def optimal_periodic_pos_given_ring(
    crib_pos: np.ndarray,
    k_pos_req: np.ndarray,
    ring_ok: np.ndarray,
    p_pos: int,
) -> tuple[int, np.ndarray]:
    """Given boolean mask ring_ok (len 24), find optimal periodic pos key mod 13."""
    key_pos = np.zeros(p_pos, dtype=np.int32)
    total = 0
    for r in range(p_pos):
        mask = (crib_pos % p_pos == r) & ring_ok
        vals = k_pos_req[mask]
        if vals.size == 0:
            key_pos[r] = 0
            continue
        bc = np.bincount(vals, minlength=13)
        best_k = int(np.argmax(bc))
        key_pos[r] = best_k
        total += int(bc[best_k])
    return total, key_pos


def run_part_b(ciphertext: str, crib_chars: dict[int, str]) -> dict:
    crib_pos, targets = precompute_crib_targets(ciphertext, crib_chars)
    pos_all = np.arange(len(ciphertext), dtype=np.int32)
    tested = 0
    best_crib_lowdof = Hit(0, 0.0, 1e9, "", "")
    best_crib_any = Hit(0, 0.0, 1e9, "", "")
    best_ioc = Hit(0, 0.0, 1e9, "", "")
    exact_24_hits: list[Hit] = []

    def record(score: int, pt: str, desc: str, low_dof: bool = True):
        nonlocal best_crib_lowdof, best_crib_any, best_ioc
        ioc = index_of_coincidence(pt)
        chi2 = chi_squared_english(pt)
        h = Hit(score, ioc, chi2, desc, pt)
        if score > best_crib_any.score or (score == best_crib_any.score and ioc > best_crib_any.ioc):
            best_crib_any = h
        if low_dof and (score > best_crib_lowdof.score or (score == best_crib_lowdof.score and ioc > best_crib_lowdof.ioc)):
            best_crib_lowdof = h
        if ioc > best_ioc.ioc:
            best_ioc = h
        if score == len(crib_pos):
            exact_24_hits.append(h)

    # --- B1a: Exact Z_2 x Z_13 Periodic (p_ring in 1..12) x Periodic (p_pos in 1..13) ---
    # First check exact consistency & optimal periodic keys for all (p_ring, p_pos)
    for t in targets:
        # For each p_ring in 1..12, find optimal ring key (mod 2) and its match count
        ring_keys = {}
        ring_scores = {}
        for p_ring in range(1, 13):
            rk = np.zeros(p_ring, dtype=np.int32)
            r_score = 0
            for r in range(p_ring):
                vals = t["k_ring_req"][crib_pos % p_ring == r]
                if vals.size == 0:
                    continue
                ones = int(np.sum(vals))
                zeros = int(vals.size - ones)
                if ones >= zeros:
                    rk[r] = 1
                    r_score += ones
                else:
                    rk[r] = 0
                    r_score += zeros
            ring_keys[p_ring] = rk
            ring_scores[p_ring] = r_score

        for p_pos in range(1, 14):
            for p_ring in range(1, 13):
                # Count all 2^p_ring x 13^p_pos space via exact per-coset maximization
                # Note: When p_ring and p_pos are not coprime, optimizing ring first is exact
                # whenever either ring or pos is 24/24 consistent; for general joint optimum
                # with small p_ring (<= 10), we also sweep all 2^p_ring patterns below!
                rk = ring_keys[p_ring]
                ring_ok = (rk[crib_pos % p_ring] == t["k_ring_req"])
                score, pk = optimal_periodic_pos_given_ring(crib_pos, t["k_pos_req"], ring_ok, p_pos)
                tested += 1
                if score >= 14 or score == len(crib_pos) or (p_pos <= 6 and p_ring <= 6 and score >= 8):
                    k_ring_full = rk[pos_all % p_ring]
                    k_pos_full = pk[pos_all % p_pos]
                    pt = decode_arr(decrypt_z2x13(t["ct_arr"], k_ring_full, k_pos_full, t["mode"]), t["alpha"])
                    desc = f"B1:{t['alpha_name']}/{t['mode']} p_pos={p_pos} p_ring={p_ring} (opt)"
                    record(score, pt, desc, low_dof=(p_pos <= 6 and p_ring <= 6))

    # --- B1b: Structured Ring Schedules (every-k flip k=1..12, clock-hand H) x Periodic & Progressive pos ---
    structured_rings: list[tuple[str, np.ndarray]] = []
    for k in range(1, 13):
        for r0 in (0, 1):
            structured_rings.append((f"every_{k}_r0={r0}", ((pos_all // k) ^ r0) & 1))
    for H in (5, 6, 12, 13, 24, 30, 60):
        for r0 in (0, 1):
            structured_rings.append((f"hand_{H}_r0={r0}", ((pos_all // H) ^ r0) & 1))
    # Exhaustive binary periodic ring patterns for p_ring = 1..8 (510 patterns)
    for p_ring in range(1, 9):
        for mask in range(1 << p_ring):
            pat = np.array([(mask >> b) & 1 for b in range(p_ring)], dtype=np.int32)
            structured_rings.append((f"per{p_ring}_{mask:0{p_ring}b}", pat[pos_all % p_ring]))

    ring_mat = np.stack([r[1] for r in structured_rings], axis=0)  # (R, 97)
    ring_crib_mat = ring_mat[:, crib_pos]  # (R, 24)
    n_rings = ring_mat.shape[0]

    # B1b-i: Structured ring x Periodic pos (p_pos = 1..13)
    for t in targets:
        ring_ok_mat = (ring_crib_mat == t["k_ring_req"][None, :])  # (R, 24)
        for p_pos in range(1, 14):
            # Vectorized exact optimal pos key per residue class
            total_scores = np.zeros(n_rings, dtype=np.int16)
            for r in range(p_pos):
                idx_r = np.where(crib_pos % p_pos == r)[0]
                if idx_r.size == 0:
                    continue
                vals_r = t["k_pos_req"][idx_r]  # (L_r,)
                ok_r = ring_ok_mat[:, idx_r]  # (R, L_r)
                # Count matches for each candidate k in 0..12
                counts_r = np.zeros((n_rings, 13), dtype=np.int16)
                for j in range(idx_r.size):
                    counts_r[:, vals_r[j]] += ok_r[:, j]
                total_scores += np.max(counts_r, axis=1)
            tested += n_rings
            best_r_idx = int(np.argmax(total_scores))
            best_s = int(total_scores[best_r_idx])
            if best_s >= (len(crib_pos) if p_pos > 6 else max(best_crib_lowdof.score, 9)):
                r_name, r_full = structured_rings[best_r_idx]
                _, pk = optimal_periodic_pos_given_ring(crib_pos, t["k_pos_req"], ring_ok_mat[best_r_idx], p_pos)
                pt = decode_arr(decrypt_z2x13(t["ct_arr"], r_full, pk[pos_all % p_pos], t["mode"]), t["alpha"])
                desc = f"B1b:{t['alpha_name']}/{t['mode']} p_pos={p_pos} ring={r_name}"
                record(best_s, pt, desc, low_dof=(p_pos <= 6))

    # --- B2: Progressive pos shift mod 13 x Structured Ring + Wraparound Ring Flip ---
    # k_pos(i) = (k0 + (i // step) * dk) mod 13, step in 1..13, dk in 0..12, k0 in 0..12
    for step in range(1, 14):
        ticks_c = crib_pos // step  # (24,)
        ticks_all = pos_all // step  # (97,)
        for dk in range(0, 13):
            base_c = (ticks_c * dk) % 13  # (24,)
            for t in targets:
                diff_pos = (t["k_pos_req"] - base_c) % 13  # (24,)
                # Check all 13 values of k0 against all n_rings structured ring schedules
                ring_ok_mat = (ring_crib_mat == t["k_ring_req"][None, :])  # (R, 24)
                pos_ok_mat = (diff_pos[None, :] == np.arange(13, dtype=np.int32)[:, None])  # (13, 24)
                # Matrix multiply (R, 24) @ (24, 13) -> (R, 13) joint matches!
                joint = ring_ok_mat.astype(np.int16) @ pos_ok_mat.T.astype(np.int16)
                tested += n_rings * 13
                max_flat = int(np.argmax(joint))
                r_idx, k0 = divmod(max_flat, 13)
                sc = int(joint[r_idx, k0])
                if sc >= max(best_crib_lowdof.score, 9):
                    r_name, r_full = structured_rings[r_idx]
                    k_pos_full = (k0 + ticks_all * dk) % 13
                    pt = decode_arr(decrypt_z2x13(t["ct_arr"], r_full, k_pos_full, t["mode"]), t["alpha"])
                    desc = f"B2:{t['alpha_name']}/{t['mode']} prog(step={step},dk={dk},k0={k0}) ring={r_name}"
                    record(sc, pt, desc, low_dof=True)

            # Also test wraparound ring flip:
            # (a) dial wraparound: ring flips when (k0 + (i // step)*dk) // 13 is odd
            # (b) letter+key carry wraparound: ring flips when (p_pos + k_pos) >= 13
            for k0 in range(13):
                k_pos_full = (k0 + ticks_all * dk) % 13
                k_pos_c = k_pos_full[crib_pos]
                dial_wrap = ((k0 + ticks_all * dk) // 13) & 1
                for t in targets:
                    pos_ok = (k_pos_c == t["k_pos_req"])
                    for r0 in (0, 1):
                        # (a) dial wraparound
                        r_sched = dial_wrap ^ r0
                        sc = int(np.sum(pos_ok & (r_sched[crib_pos] == t["k_ring_req"])))
                        tested += 1
                        if sc >= max(best_crib_lowdof.score, 8):
                            pt = decode_arr(decrypt_z2x13(t["ct_arr"], r_sched, k_pos_full, t["mode"]), t["alpha"])
                            record(sc, pt, f"B2-dialwrap:{t['alpha_name']}/{t['mode']} step={step} dk={dk} k0={k0} r0={r0}", True)

                        # (b) carry wraparound on pos addition/subtraction
                        # Encrypt: if p_pos + k_pos >= 13 (vig), flip ring (XOR r0)
                        c_pos_c = t["ct_crib"] % 13
                        p_pos_c = t["pt_crib"] % 13
                        if t["mode"] == "vig":
                            carry_c = ((p_pos_c + k_pos_c) >= 13).astype(np.int32)
                        elif t["mode"] == "beau":
                            carry_c = ((k_pos_c - p_pos_c) < 0).astype(np.int32)
                        else:
                            carry_c = ((p_pos_c - k_pos_c) < 0).astype(np.int32)
                        sc2 = int(np.sum(pos_ok & ((carry_c ^ r0) == t["k_ring_req"])))
                        tested += 1
                        if sc2 >= max(best_crib_lowdof.score, 8):
                            # Decrypt full: invert pos first, then compute carry from p_pos
                            c_pos_f = t["ct_arr"] % 13
                            if t["mode"] == "vig":
                                p_pos_f = (c_pos_f - k_pos_full) % 13
                                carry_f = ((p_pos_f + k_pos_full) >= 13).astype(np.int32)
                            elif t["mode"] == "beau":
                                p_pos_f = (k_pos_full - c_pos_f) % 13
                                carry_f = ((k_pos_full - p_pos_f) < 0).astype(np.int32)
                            else:
                                p_pos_f = (c_pos_f + k_pos_full) % 13
                                carry_f = ((p_pos_f - k_pos_full) < 0).astype(np.int32)
                            p_ring_f = (t["ct_arr"] // 13) ^ carry_f ^ r0
                            pt = decode_arr(p_ring_f * 13 + p_pos_f, t["alpha"])
                            record(sc2, pt, f"B2-carry:{t['alpha_name']}/{t['mode']} step={step} dk={dk} k0={k0} r0={r0}", True)

    # --- B3: Autokey Ring Schedule (CT-autokey and PT-autokey, lag=1..12) x Periodic pos (1..8) ---
    for t in targets:
        c_ring_full = t["ct_arr"] // 13
        for lag in range(1, 13):
            # CT-autokey ring: k_ring[i] = c_ring[i - lag] ^ flip (for i >= lag)
            for flip in (0, 1):
                k_ring_ct = np.zeros(len(ciphertext), dtype=np.int32)
                k_ring_ct[lag:] = c_ring_full[:-lag] ^ flip
                ring_ok = (k_ring_ct[crib_pos] == t["k_ring_req"])
                for p_pos in range(1, 9):
                    sc, pk = optimal_periodic_pos_given_ring(crib_pos, t["k_pos_req"], ring_ok, p_pos)
                    tested += 1
                    if sc >= max(best_crib_lowdof.score, 9):
                        pt = decode_arr(decrypt_z2x13(t["ct_arr"], k_ring_ct, pk[pos_all % p_pos], t["mode"]), t["alpha"])
                        record(sc, pt, f"B3-CTautokey:{t['alpha_name']}/{t['mode']} lag={lag} flip={flip} p_pos={p_pos}", p_pos <= 6)

            # PT-autokey ring: p_ring[i] = c_ring[i] ^ p_ring[i - lag] ^ flip
            # For lag <= 6, test all 2^lag primers exhaustively
            if lag <= 6:
                for mask in range(1 << lag):
                    p_ring_full = np.zeros(len(ciphertext), dtype=np.int32)
                    for b in range(lag):
                        p_ring_full[b] = (mask >> b) & 1
                    for flip in (0, 1):
                        for i in range(lag, len(ciphertext)):
                            p_ring_full[i] = c_ring_full[i] ^ p_ring_full[i - lag] ^ flip
                        ring_ok = (p_ring_full[crib_pos] == (t["pt_crib"] // 13))
                        for p_pos in range(1, 9):
                            sc, pk = optimal_periodic_pos_given_ring(crib_pos, t["k_pos_req"], ring_ok, p_pos)
                            tested += 1
                            if sc >= max(best_crib_lowdof.score, 10):
                                k_ring_eff = c_ring_full ^ p_ring_full
                                pt = decode_arr(decrypt_z2x13(t["ct_arr"], k_ring_eff, pk[pos_all % p_pos], t["mode"]), t["alpha"])
                                record(
                                    sc,
                                    pt,
                                    f"B3-PTautokey:{t['alpha_name']}/{t['mode']} lag={lag} mask={mask} flip={flip} p_pos={p_pos}",
                                    p_pos <= 6,
                                )

    return {
        "tested": tested,
        "best_crib_lowdof": best_crib_lowdof,
        "best_crib_any": best_crib_any,
        "best_ioc": best_ioc,
        "exact_24_hits": exact_24_hits[:5],
    }


# =============================================================================
# PART C: 12-Hour / 13-Column Clockwise Spiral & Dial-Spoke Transpositions
# =============================================================================

def spiral_coords(rows: int, cols: int, clockwise: bool = True, corner: int = 0) -> list[tuple[int, int]]:
    """Generate spiral coordinates for a rows x cols grid starting at corner 0..3 (TL, TR, BR, BL)."""
    top, bottom, left, right = 0, rows - 1, 0, cols - 1
    coords: list[tuple[int, int]] = []
    if clockwise:
        # 0:TL(R,D,L,U), 1:TR(D,L,U,R), 2:BR(L,U,R,D), 3:BL(U,R,D,L)
        d = corner
        while top <= bottom and left <= right:
            if d == 0:
                for c in range(left, right + 1):
                    coords.append((top, c))
                top += 1
            elif d == 1:
                for r in range(top, bottom + 1):
                    coords.append((r, right))
                right -= 1
            elif d == 2:
                for c in range(right, left - 1, -1):
                    coords.append((bottom, c))
                bottom -= 1
            else:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, left))
                left += 1
            d = (d + 1) % 4
    else:
        # CCW: 0:TL(D,R,U,L), 1:BL(R,U,L,D), 2:BR(U,L,D,R), 3:TR(L,D,R,U)
        d = corner
        while top <= bottom and left <= right:
            if d == 0:
                for r in range(top, bottom + 1):
                    coords.append((r, left))
                left += 1
            elif d == 1:
                for c in range(left, right + 1):
                    coords.append((bottom, c))
                bottom -= 1
            elif d == 2:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, right))
                right -= 1
            else:
                for c in range(right, left - 1, -1):
                    coords.append((top, c))
                top += 1
            d = (d + 1) % 4
    return coords


def build_clock_permutations(length: int = 97) -> list[tuple[str, np.ndarray]]:
    """Build deduplicated 12-hour (8x12+1) & 13-spoke (7x13+6) spiral & dial-spoke permutations.

    Convention: out[j] = inp[perm[j]] (gather permutation).
    """
    seen: set[bytes] = set()
    perms: list[tuple[str, np.ndarray]] = []

    def add_perm(name: str, p: list[int]):
        if len(p) != length or len(set(p)) != length:
            return
        arr = np.array(p, dtype=np.int32)
        key = arr.tobytes()
        if key not in seen:
            seen.add(key)
            perms.append((name, arr))
        inv = np.argsort(arr).astype(np.int32)
        inv_key = inv.tobytes()
        if inv_key not in seen:
            seen.add(inv_key)
            perms.append((name + "_inv", inv))

    # 1. Rectangular Spirals for 12-col (8x12+1, 9x12 ragged, 12x8+1, 12x9 ragged)
    #    and 13-col (7x13+6, 8x13 ragged, 13x7+6, 13x8 ragged)
    grid_specs = [
        (9, 12, "ragged"),
        (12, 9, "ragged"),
        (8, 13, "ragged"),
        (13, 8, "ragged"),
        (8, 12, "tail"),
        (8, 12, "head"),
        (12, 8, "tail"),
        (12, 8, "head"),
        (7, 13, "tail"),
        (7, 13, "head"),
        (13, 7, "tail"),
        (13, 7, "head"),
    ]
    for rows, cols, mode in grid_specs:
        core_n = rows * cols
        for cw in (True, False):
            dir_s = "CW" if cw else "CCW"
            for corner in range(4):
                coords = spiral_coords(rows, cols, clockwise=cw, corner=corner)
                for outward in (False, True):
                    c_seq = list(reversed(coords)) if outward else coords
                    io_s = "out" if outward else "in"
                    if mode == "ragged":
                        p = [r * cols + c for (r, c) in c_seq if r * cols + c < length]
                        add_perm(f"spiral_{rows}x{cols}_rag_{dir_s}_c{corner}_{io_s}", p)
                    elif mode == "tail":
                        extra = length - core_n
                        p = [r * cols + c for (r, c) in c_seq] + list(range(core_n, length))
                        add_perm(f"spiral_{rows}x{cols}_tail{extra}_{dir_s}_c{corner}_{io_s}", p)
                    elif mode == "head":
                        extra = length - core_n
                        p = list(range(extra)) + [extra + r * cols + c for (r, c) in c_seq]
                        add_perm(f"spiral_{rows}x{cols}_head{extra}_{dir_s}_c{corner}_{io_s}", p)

    # 2. Concentric Dial-Spoke Transpositions for W = 12 (8x12+1) and W = 13 (7x13+6)
    for W in (12, 13):
        full_rings = length // W
        rem = length % W
        coprime_steps = [s for s in range(1, W) if gcd(s, W) == 1]

        # (a) Ragged rings (indices 0..length-1 written along rings 0..full_rings)
        for ring_cw in (True, False):
            # Map (ring, spoke) -> linear index
            ring_order = lambda s: s if ring_cw else ((-s) % W)
            for h0 in range(W):
                for step in coprime_steps:
                    spoke_seq = [(h0 + k * step) % W for k in range(W)]
                    for spoke_dir in ("in2out", "out2in", "alt"):
                        p = []
                        for si, sp in enumerate(spoke_seq):
                            col = ring_order(sp)
                            col_cells = [r * W + col for r in range(full_rings + 1) if r * W + col < length]
                            if spoke_dir == "out2in" or (spoke_dir == "alt" and si % 2 == 1):
                                col_cells = list(reversed(col_cells))
                            p.extend(col_cells)
                        add_perm(f"dial{W}_rag_{'CW' if ring_cw else 'CCW'}_h{h0}_st{step}_{spoke_dir}", p)

        # (b) Hub-centered (for W=12, hub is the +1 char at start or end; for W=13, +6 at start or end)
        for hub_pos in ("hub0", "hubEnd"):
            offset = rem if hub_pos == "hub0" else 0
            hub_indices = list(range(rem)) if hub_pos == "hub0" else list(range(full_rings * W, length))
            for h0 in range(W):
                for step in coprime_steps:
                    spoke_seq = [(h0 + k * step) % W for k in range(W)]
                    for spoke_dir in ("in2out", "out2in", "alt"):
                        p = []
                        for si, sp in enumerate(spoke_seq):
                            col_cells = [offset + r * W + sp for r in range(full_rings)]
                            if spoke_dir == "out2in" or (spoke_dir == "alt" and si % 2 == 1):
                                col_cells = list(reversed(col_cells))
                            p.extend(col_cells)
                        p_full = hub_indices + p if hub_pos == "hub0" else p + hub_indices
                        add_perm(f"dial{W}_{hub_pos}_h{h0}_st{step}_{spoke_dir}", p_full)

    return perms


def run_part_c(ciphertext: str, crib_chars: dict[int, str], perms: list[tuple[str, np.ndarray]]) -> dict:
    crib_pos, _ = precompute_crib_targets(ciphertext, crib_chars)
    pos_all = np.arange(len(ciphertext), dtype=np.int32)
    n_perms = len(perms)
    perm_mat = np.stack([p[1] for p in perms], axis=0)  # (P, 97)
    inv_perm_mat = np.argsort(perm_mat, axis=1).astype(np.int32)  # (P, 97)

    tested = 0
    best_crib_lowp = Hit(0, 0.0, 1e9, "", "")  # p in 1..8
    best_crib_any = Hit(0, 0.0, 1e9, "", "")   # p in 1..12
    best_ioc = Hit(0, 0.0, 1e9, "", "")
    exact_24_hits: list[Hit] = []

    def record(score: int, pt: str, desc: str, p_val: int):
        nonlocal best_crib_lowp, best_crib_any, best_ioc
        ioc = index_of_coincidence(pt)
        chi2 = chi_squared_english(pt)
        h = Hit(score, ioc, chi2, desc, pt)
        if score > best_crib_any.score or (score == best_crib_any.score and ioc > best_crib_any.ioc):
            best_crib_any = h
        if p_val <= 8 and (score > best_crib_lowp.score or (score == best_crib_lowp.score and ioc > best_crib_lowp.ioc)):
            best_crib_lowp = h
        if ioc > best_ioc.ioc:
            best_ioc = h
        if score == len(crib_pos):
            exact_24_hits.append(h)

    def eval_periodic_batch(
        k_req_batch: np.ndarray,
        key_idx_batch: np.ndarray,
        ct_arr: np.ndarray,
        alpha: str,
        alpha_name: str,
        mode: str,
        order_name: str,
    ):
        """Evaluate periods p=1..12 across all P permutations in vectorized NumPy.

        k_req_batch: (P, 24) required key values at the 24 crib positions
        key_idx_batch: (P, 24) position indices modulo which the periodic key repeats
                       (for Order 1 Sub->Trans, this is crib_pos; for Order 2 Trans->Sub, this is T(crib_pos))
        """
        nonlocal tested
        row_idx = np.arange(n_perms)[:, None]
        for p in range(1, 13):
            res_batch = key_idx_batch % p  # (P, 24)
            total_scores = np.zeros(n_perms, dtype=np.int16)
            for r in range(p):
                counts = np.zeros((n_perms, 26), dtype=np.int16)
                mask = (res_batch == r)  # (P, 24)
                # Accumulate counts where mask is True
                for j in range(len(crib_pos)):
                    m_j = mask[:, j]
                    if np.any(m_j):
                        counts[m_j, k_req_batch[m_j, j]] += 1
                total_scores += np.max(counts, axis=1)
            tested += n_perms

            max_idx = int(np.argmax(total_scores))
            max_sc = int(total_scores[max_idx])

            # Check if we have a 24/24 hit or a new best for low-p / overall
            thresh = len(crib_pos) if p > 8 else max(best_crib_lowp.score, 9)
            if max_sc >= thresh or max_sc > best_crib_any.score:
                cand_indices = np.where(total_scores >= max(max_sc, thresh))[0][:3]
                for ci in cand_indices:
                    ci = int(ci)
                    sc = int(total_scores[ci])
                    # Reconstruct optimal periodic key of length p
                    key_p = np.zeros(p, dtype=np.int32)
                    res_ci = key_idx_batch[ci] % p
                    for r in range(p):
                        vals = k_req_batch[ci, res_ci == r]
                        if vals.size > 0:
                            key_p[r] = int(np.argmax(np.bincount(vals, minlength=26)))
                    if order_name == "SubThenTrans":
                        # Undo transposition first (inter = ct[perm]), then decrypt periodically
                        inter = ct_arr[perm_mat[ci]]
                        pt_arr = decrypt_mod26(inter, key_p[pos_all % p], mode)
                    else:
                        # Decrypt periodically first, then undo transposition (pt = dec[perm])
                        dec = decrypt_mod26(ct_arr, key_p[pos_all % p], mode)
                        pt_arr = dec[perm_mat[ci]]
                    pt = decode_arr(pt_arr, alpha)
                    desc = f"C:{order_name}/{alpha_name}/{mode} p={p} perm={perms[ci][0]}"
                    record(sc, pt, desc, p)

    # Precompute crib positions broadcast for Order 1
    crib_pos_broadcast = np.broadcast_to(crib_pos[None, :], (n_perms, len(crib_pos)))
    # For Order 2: if decrypt is pt[i] = dec[perm[i]], then crib char PT[i] sits at CT index j = perm[i]
    ct_idx_order2 = perm_mat[:, crib_pos]  # (P, 24)

    for alpha_name, alpha in ALPHABETS.items():
        ct_arr = encode_text(ciphertext, alpha)
        pt_crib = np.array([alpha.index(crib_chars[int(i)]) for i in crib_pos], dtype=np.int32)
        # In both orders, ct_val aligned with PT[i] is ct_arr[perm[i]]!
        # Proof:
        #  - Order 1 (Sub->Trans): inter[i] = ct[perm[i]] = Enc(PT[i], K[i % p])
        #  - Order 2 (Trans->Sub): dec[j] = PT[inv_perm[j]], so PT[i] = dec[perm[i]] = Dec(ct[perm[i]], K[perm[i] % p])
        # Thus ct_aligned is IDENTICAL (ct_arr[perm[:, crib_pos]]), only key_idx differs!
        ct_aligned = ct_arr[ct_idx_order2]  # (P, 24)
        for mode in MODES:
            k_req_batch = required_key_mod26(ct_aligned, pt_crib[None, :], mode)
            # Order 1: Sub then Trans (key repeats mod p on plaintext index i)
            eval_periodic_batch(k_req_batch, crib_pos_broadcast, ct_arr, alpha, alpha_name, mode, "SubThenTrans")
            # Order 2: Trans then Sub (key repeats mod p on ciphertext index perm[i])
            eval_periodic_batch(k_req_batch, ct_idx_order2, ct_arr, alpha, alpha_name, mode, "TransThenSub")

    return {
        "n_perms": n_perms,
        "tested": tested,
        "best_crib_lowp": best_crib_lowp,
        "best_crib_any": best_crib_any,
        "best_ioc": best_ioc,
        "exact_24_hits": exact_24_hits[:5],
    }


# =============================================================================
# Synthetic Roundtrip Self-Tests
# =============================================================================

def make_synthetic_pt() -> str:
    """97-char English-like synthetic plaintext with exact K4 cribs embedded."""
    base = list(
        "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGANDFINDSASECRETCLOCKINTHEGARDEN"
        "NEARBERLINATMIDNIGHTBYTHEWALLXY"
    )[:97]
    for pos, ch in CRIB_CHARS.items():
        base[pos] = ch
    pt = "".join(base)
    assert len(pt) == 97 and check_cribs(pt) == (24, 24)
    return pt


def run_self_tests(perms: list[tuple[str, np.ndarray]]) -> None:
    pt = make_synthetic_pt()
    pos_all = np.arange(97, dtype=np.int32)

    # Test A1: Two-hand additive shift (KRYPTOS, Beau, H=12, step_m=1, sign=-, s0=7, dm=5, dh=3, mod=26)
    alpha = KRYPTOS_ALPHABET
    pt_arr = encode_text(pt, alpha)
    ks_a1 = (7 + (pos_all // 12) * 3 - pos_all * 5) % 26
    ct_a1 = decode_arr(encrypt_mod26(pt_arr, ks_a1, "beau"), alpha)
    res_a1 = run_part_a(ct_a1, CRIB_CHARS)
    assert res_a1["best_crib"].score == 24 and res_a1["best_crib"].plaintext == pt, (
        f"Self-test A1 failed: {res_a1['best_crib']}"
    )

    # Test A2: Two-hand AM/PM alignment toggle (STD, Vig, H=13, h0=4, m0=9, dm=7, dh=2, sign=+)
    pt_arr_std = encode_text(pt, STD_ALPHABET)
    mh = (9 + pos_all * 7) % 13
    hh = (4 + (pos_all // 13) * 2) % 13
    rf = np.cumsum(mh == hh) & 1
    ks_a2 = ((hh + mh) % 13 + 13 * rf) % 26
    ct_a2 = decode_arr(encrypt_mod26(pt_arr_std, ks_a2, "vig"), STD_ALPHABET)
    res_a2 = run_part_a(ct_a2, CRIB_CHARS)
    assert res_a2["best_crib"].score == 24 and res_a2["best_crib"].plaintext == pt, (
        f"Self-test A2 failed: {res_a2['best_crib']}"
    )

    # Test B: Z_2 x Z_13 progressive pos + every-3 ring flip (KRYPTOS, Var)
    k_pos_b = (4 + (pos_all // 5) * 7) % 13
    k_ring_b = ((pos_all // 3) ^ 1) & 1
    ct_b = decode_arr(encrypt_z2x13(pt_arr, k_ring_b, k_pos_b, "var"), alpha)
    res_b = run_part_b(ct_b, CRIB_CHARS)
    assert res_b["best_crib_lowdof"].score == 24 and res_b["best_crib_lowdof"].plaintext == pt, (
        f"Self-test B failed: {res_b['best_crib_lowdof']}"
    )

    # Test C: 12-hour spiral (SubThenTrans) and 13-spoke dial (TransThenSub)
    # Pick a spiral perm and a dial13 perm from perms
    spiral_idx = next(i for i, (name, _) in enumerate(perms) if name.startswith("spiral_8x12_tail1_CW"))
    dial13_idx = next(i for i, (name, _) in enumerate(perms) if name.startswith("dial13_rag_CW_h3_st5"))

    # C1: SubThenTrans with p=5 (STD, Vig)
    p_sp = perms[spiral_idx][1]
    inv_sp = np.argsort(p_sp)
    key5 = np.array([3, 14, 7, 21, 9], dtype=np.int32)
    inter_c1 = encrypt_mod26(pt_arr_std, key5[pos_all % 5], "vig")
    # Decrypt does inter = ct[p_sp], so ct[p_sp[i]] = inter[i] => ct = inter[inv_sp]
    ct_c1 = decode_arr(inter_c1[inv_sp], STD_ALPHABET)
    res_c1 = run_part_c(ct_c1, CRIB_CHARS, [perms[spiral_idx]])
    assert res_c1["best_crib_lowp"].score == 24 and res_c1["best_crib_lowp"].plaintext == pt, (
        f"Self-test C1 failed: {res_c1['best_crib_lowp']}"
    )

    # C2: TransThenSub with p=6 (KRYPTOS, Beau)
    p_d13 = perms[dial13_idx][1]
    inv_d13 = np.argsort(p_d13)
    key6 = np.array([11, 2, 19, 5, 23, 8], dtype=np.int32)
    # Decrypt does pt = dec[p_d13], so dec = pt[inv_d13], then ct = Enc(dec, K[j%6])
    dec_c2 = pt_arr[inv_d13]
    ct_c2 = decode_arr(encrypt_mod26(dec_c2, key6[pos_all % 6], "beau"), alpha)
    res_c2 = run_part_c(ct_c2, CRIB_CHARS, [perms[dial13_idx]])
    assert res_c2["best_crib_lowp"].score == 24 and res_c2["best_crib_lowp"].plaintext == pt, (
        f"Self-test C2 failed: {res_c2['best_crib_lowp']}"
    )
    print("[PASS] All 5 synthetic roundtrip self-tests (A1, A2, B, C1, C2) passed with 24/24 exact PT recovery!")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H85: 12-Hour Analog Clock (13 Letters x 2 Rings) ===")
    print(f"K4 ciphertext len={len(K4_CIPHERTEXT)}, IoC={index_of_coincidence(K4_CIPHERTEXT):.4f}")

    perms = build_clock_permutations(N)
    print(f"Built {len(perms)} unique 12-hour/13-spoke spiral & dial-spoke permutations.")

    t_st = time.perf_counter()
    run_self_tests(perms)
    print(f"Self-tests completed in {time.perf_counter() - t_st:.2f}s\n")

    # Part A
    ta = time.perf_counter()
    res_a = run_part_a(K4_CIPHERTEXT, CRIB_CHARS)
    dt_a = time.perf_counter() - ta
    print(f"[Part A: Two-Hand Angular Shift & AM/PM Crossing] tested={res_a['tested']:,} ({dt_a:.2f}s)")
    print(f"  Best crib: {res_a['best_crib'].score}/24 | IoC={res_a['best_crib'].ioc:.4f} | {res_a['best_crib'].desc}")
    print(f"    PT: {res_a['best_crib'].plaintext}")
    print(f"  Best IoC : {res_a['best_ioc'].ioc:.4f} | crib={res_a['best_ioc'].score}/24 | {res_a['best_ioc'].desc}\n")

    # Part B
    tb = time.perf_counter()
    res_b = run_part_b(K4_CIPHERTEXT, CRIB_CHARS)
    dt_b = time.perf_counter() - tb
    print(f"[Part B: Z_2 x Z_13 Ring-Swap + 13-Dial Rotation] tested={res_b['tested']:,} ({dt_b:.2f}s)")
    print(f"  Best crib (low-DoF): {res_b['best_crib_lowdof'].score}/24 | IoC={res_b['best_crib_lowdof'].ioc:.4f} | {res_b['best_crib_lowdof'].desc}")
    print(f"    PT: {res_b['best_crib_lowdof'].plaintext}")
    print(f"  Best crib (any p)  : {res_b['best_crib_any'].score}/24 | IoC={res_b['best_crib_any'].ioc:.4f} | {res_b['best_crib_any'].desc}")
    print(f"  Best IoC           : {res_b['best_ioc'].ioc:.4f} | crib={res_b['best_ioc'].score}/24 | {res_b['best_ioc'].desc}")
    print(f"  Exact 24/24 hits   : {len(res_b['exact_24_hits'])}\n")

    # Part C
    tc = time.perf_counter()
    res_c = run_part_c(K4_CIPHERTEXT, CRIB_CHARS, perms)
    dt_c = time.perf_counter() - tc
    print(f"[Part C: 12h/13-Spoke Spiral & Dial Transposition x Periodic p=1..12] perms={res_c['n_perms']:,}, tested={res_c['tested']:,} ({dt_c:.2f}s)")
    print(f"  Best crib (p<=8) : {res_c['best_crib_lowp'].score}/24 | IoC={res_c['best_crib_lowp'].ioc:.4f} | {res_c['best_crib_lowp'].desc}")
    print(f"    PT: {res_c['best_crib_lowp'].plaintext}")
    print(f"  Best crib (p<=12): {res_c['best_crib_any'].score}/24 | IoC={res_c['best_crib_any'].ioc:.4f} | {res_c['best_crib_any'].desc}")
    print(f"  Best IoC         : {res_c['best_ioc'].ioc:.4f} | crib={res_c['best_ioc'].score}/24 | {res_c['best_ioc'].desc}")
    print(f"  Exact 24/24 hits : {len(res_c['exact_24_hits'])}\n")

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    overall_best_crib = max(
        [res_a["best_crib"], res_b["best_crib_lowdof"], res_c["best_crib_lowp"]],
        key=lambda h: (h.score, h.ioc),
    )
    overall_best_any = max(
        [res_a["best_crib"], res_b["best_crib_any"], res_c["best_crib_any"]],
        key=lambda h: (h.score, h.ioc),
    )
    overall_best_ioc = max(
        [res_a["best_ioc"], res_b["best_ioc"], res_c["best_ioc"]],
        key=lambda h: h.ioc,
    )
    dt_total = time.perf_counter() - t0
    print("=== H85 SUMMARY ===")
    print(f"Total tested       : {total_tested:,}")
    print(f"Best crib (low-DoF): {overall_best_crib.score}/24 (IoC={overall_best_crib.ioc:.4f}) [{overall_best_crib.desc}]")
    print(f"Best crib (high-p) : {overall_best_any.score}/24 (IoC={overall_best_any.ioc:.4f}) [{overall_best_any.desc}]")
    print(f"Best IoC           : {overall_best_ioc.ioc:.4f} (crib={overall_best_ioc.score}/24) [{overall_best_ioc.desc}]")
    print(f"Total runtime      : {dt_total:.2f}s")


if __name__ == "__main__":
    main()
