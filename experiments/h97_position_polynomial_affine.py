"""Experiment H97: Position-Polynomial & Affine-Index Keying for Kryptos K4.

Tests position-dependent polynomial and affine cipher families that flatten the
Index of Coincidence (IoC) and evade standard periodic detectors:

- Part A (1D Position Polynomials & Affine-Letter Multipliers):
    * A1: Quadratic + Affine-Letter: C[i] = (m*P[i] + a*i^2 + b*i + c) mod 26
          (plus Beaufort/Variant signs), all 12 coprime m, a,b,c in 0..25,
          over STD & KRYPTOS alphabets.
    * A2: Cubic Position Key: K[i] = (d*i^3 + a*i^2 + b*i + c) mod 26,
          all 26^4 = 456,976 polynomials over STD & KRYPTOS x Vig/Beau/Var.
    * A3: Quadratic + Periodic Keyword: K[i] = (a*i^2 + b*i + key[i % p]) mod 26,
          all a,b in 0..25 x p = 1..10, solving key[i % p] analytically on the
          24 official cribs.

- Part B (2D Sculpture Coordinate Polynomial Keys):
    * Uses K4's exact physical (r_i, c_i) coordinates from k4.sculpture_layout
      (rows 24..27, cols 0..30 [0-indexed] and rows 25..28, cols 1..31 [1-indexed]).
    * B1: 2D Bilinear: K[i] = (a*r_i + b*c_i + d*r_i*c_i + e) mod 26
          (all 26^4 = 456,976 polynomials x 2 coord bases x STD/KRYPTOS x Vig/Beau/Var).
    * B2: 2D Quadratic (constant f): K[i] = (a*r_i^2 + b*c_i^2 + d*r_i + e*c_i + f) mod 26
          (exact optimization over all 26^5 = 11,881,376 polynomials per setting).
    * B3: 2D Coordinate Polynomial + Periodic Keyword (p = 2..8):
          K[i] = (a*r_i + b*c_i + key[i % p]) mod 26 and
          K[i] = (a*r_i^2 + b*c_i^2 + key[i % p]) mod 26.

- Part C (Transposition x Linear/Quadratic Position Key):
    * ~1,780 permutations: all w = 2..6 columnar transpositions (872 x fwd/inv)
      + reverse + K3-style 90-degree ragged grid rotations.
    * Combined with linear (b*i + c) and quadratic (a*i^2 + b*i + c) position keys
      in both Poly->Trans and Trans->Poly orders, over STD/KRYPTOS x Vig/Beau/Var.

Pure cryptanalysis only; verified with synthetic self-tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
import sys
import time
from pathlib import Path

import numpy as np

# Ensure workspace root is on sys.path when executed directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
)
from k4.sculpture_layout import build_sculpture_layout_payload

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES: tuple[str, ...] = ("vig", "beau", "var")
COPRIME_M: tuple[int, ...] = tuple(m for m in range(1, 26) if math.gcd(m, 26) == 1)
assert len(COPRIME_M) == 12


@dataclass
class Hit:
    part: str
    crib_score: int
    ioc: float
    desc: str
    plaintext: str


def encode_str(text: str, alphabet: str) -> np.ndarray:
    lut = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([lut[ch] for ch in text], dtype=np.int32)


def decode_arr(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def target_key_at_cribs(
    c_crib: np.ndarray, p_crib: np.ndarray, mode: str, m: int = 1
) -> np.ndarray:
    """Required key K[j] at crib positions for C, P, mode, and affine multiplier m."""
    if mode == "vig":
        # C = (m*P + K) mod 26 => K = (C - m*P) mod 26
        return (c_crib - m * p_crib) % 26
    if mode == "beau":
        # C = (K - m*P) mod 26 => K = (C + m*P) mod 26
        return (c_crib + m * p_crib) % 26
    if mode == "var":
        # C = (m*P - K) mod 26 => K = (m*P - C) mod 26
        return (m * p_crib - c_crib) % 26
    raise ValueError(f"Unknown mode: {mode}")


def decrypt_with_key(
    c_arr: np.ndarray, k_arr: np.ndarray, alphabet: str, mode: str, m: int = 1
) -> str:
    """Decrypt ciphertext indices using key stream k_arr, mode, and multiplier m."""
    m_inv = pow(m, -1, 26)
    if mode == "vig":
        p_arr = (m_inv * (c_arr - k_arr)) % 26
    elif mode == "beau":
        p_arr = (m_inv * (k_arr - c_arr)) % 26
    elif mode == "var":
        p_arr = (m_inv * (c_arr + k_arr)) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return decode_arr(p_arr, alphabet)


def encrypt_with_key(
    p_arr: np.ndarray, k_arr: np.ndarray, alphabet: str, mode: str, m: int = 1
) -> str:
    """Encrypt plaintext indices using key stream k_arr, mode, and multiplier m."""
    if mode == "vig":
        c_arr = (m * p_arr + k_arr) % 26
    elif mode == "beau":
        c_arr = (k_arr - m * p_arr) % 26
    elif mode == "var":
        c_arr = (m * p_arr - k_arr) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return decode_arr(c_arr, alphabet)


def row_mode_counts(res: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For res of shape (M, L) with values in 0..25, return (best_count, best_val)."""
    m_rows = res.shape[0]
    counts = np.bincount((res + off).ravel(), minlength=m_rows * 26).reshape(m_rows, 26)
    best_val = counts.argmax(axis=1)
    best_cnt = counts[np.arange(m_rows), best_val]
    return best_cnt, best_val


def get_k4_sculpture_coords() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (r0, c0, r1, c1) arrays of length 97 from k4.sculpture_layout."""
    payload = build_sculpture_layout_payload()
    r1_list: list[int] = []
    c1_list: list[int] = []
    chars: list[str] = []
    for row_obj in payload["rows"]:
        for cell in row_obj["cells"]:
            if cell["section"] == "K4":
                r1_list.append(cell["row"])
                c1_list.append(cell["col"])
                chars.append(cell["char"])
    assert "".join(chars) == K4_CIPHERTEXT
    r1 = np.array(r1_list, dtype=np.int32)
    c1 = np.array(c1_list, dtype=np.int32)
    return r1 - 1, c1 - 1, r1, c1


# ---------------------------------------------------------------------------
# Part A: Quadratic & Cubic Position Keys + Affine-Letter + Periodic Keyword
# ---------------------------------------------------------------------------

def run_part_a(
    ct: str,
    crib_chars: dict[int, str],
    verbose: bool = True,
) -> dict:
    crib_pos = np.array(sorted(crib_chars.keys()), dtype=np.int32)
    i_all = np.arange(len(ct), dtype=np.int32)
    i_crib = crib_pos
    i2_crib = (i_crib * i_crib) % 26
    i3_crib = (i2_crib * i_crib) % 26

    a_grid, b_grid = np.meshgrid(np.arange(26, dtype=np.int32), np.arange(26, dtype=np.int32), indexing="ij")
    a_flat = a_grid.ravel()
    b_flat = b_grid.ravel()
    ab_poly = (a_flat[:, None] * i2_crib[None, :] + b_flat[:, None] * (i_crib % 26)[None, :]) % 26
    off676 = (np.arange(676, dtype=np.int32) * 26)[:, None]

    # --- A1: Quadratic + Affine-Letter Multiplier ---
    a1_tested = 0
    a1_best = Hit("A1", -1, 0.0, "", "")
    a1_best_ioc = 0.0

    for alpha_name, alpha in ALPHABETS.items():
        c_arr = encode_str(ct, alpha)
        c_crib = c_arr[crib_pos]
        p_crib = encode_str("".join(crib_chars[int(p)] for p in crib_pos), alpha)

        for mode in MODES:
            for m in COPRIME_M:
                tgt = target_key_at_cribs(c_crib, p_crib, mode, m)
                res = (tgt[None, :] - ab_poly) % 26
                cnts, c_vals = row_mode_counts(res, off676)
                a1_tested += 676 * 26

                top_idx = int(cnts.argmax())
                top_score = int(cnts[top_idx])
                if top_score >= a1_best.crib_score:
                    a_v = int(a_flat[top_idx])
                    b_v = int(b_flat[top_idx])
                    c_v = int(c_vals[top_idx])
                    k_full = (a_v * (i_all * i_all) + b_v * i_all + c_v) % 26
                    pt = decrypt_with_key(c_arr, k_full, alpha, mode, m)
                    ioc = index_of_coincidence(pt)
                    a1_best_ioc = max(a1_best_ioc, ioc)
                    if top_score > a1_best.crib_score or (
                        top_score == a1_best.crib_score and ioc > a1_best.ioc
                    ):
                        a1_best = Hit(
                            "A1",
                            top_score,
                            ioc,
                            f"{alpha_name}/{mode} m={m} a={a_v} b={b_v} c={c_v}",
                            pt,
                        )

    # --- A2: Cubic Position Key ---
    a2_tested = 0
    a2_best = Hit("A2", -1, 0.0, "", "")
    a2_best_ioc = 0.0

    for alpha_name, alpha in ALPHABETS.items():
        c_arr = encode_str(ct, alpha)
        c_crib = c_arr[crib_pos]
        p_crib = encode_str("".join(crib_chars[int(p)] for p in crib_pos), alpha)

        for mode in MODES:
            tgt = target_key_at_cribs(c_crib, p_crib, mode, 1)
            for d_v in range(26):
                tgt_d = (tgt - d_v * i3_crib) % 26
                res = (tgt_d[None, :] - ab_poly) % 26
                cnts, c_vals = row_mode_counts(res, off676)
                a2_tested += 676 * 26

                top_idx = int(cnts.argmax())
                top_score = int(cnts[top_idx])
                if top_score >= a2_best.crib_score:
                    a_v = int(a_flat[top_idx])
                    b_v = int(b_flat[top_idx])
                    c_v = int(c_vals[top_idx])
                    k_full = (d_v * (i_all ** 3) + a_v * (i_all ** 2) + b_v * i_all + c_v) % 26
                    pt = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                    ioc = index_of_coincidence(pt)
                    a2_best_ioc = max(a2_best_ioc, ioc)
                    if top_score > a2_best.crib_score or (
                        top_score == a2_best.crib_score and ioc > a2_best.ioc
                    ):
                        a2_best = Hit(
                            "A2",
                            top_score,
                            ioc,
                            f"{alpha_name}/{mode} d={d_v} a={a_v} b={b_v} c={c_v}",
                            pt,
                        )

    # --- A3: Quadratic + Periodic Keyword (p = 1..10, analytical) ---
    a3_tested = 0
    a3_best_by_p: dict[int, Hit] = {}
    a3_best = Hit("A3", -1, 0.0, "", "")
    a3_best_ioc = 0.0

    # Precompute residue-class index slices for p = 1..10
    p_groups: dict[int, list[np.ndarray]] = {}
    for p in range(1, 11):
        p_groups[p] = [np.where(i_crib % p == r)[0] for r in range(p)]

    for alpha_name, alpha in ALPHABETS.items():
        c_arr = encode_str(ct, alpha)
        c_crib = c_arr[crib_pos]
        p_crib = encode_str("".join(crib_chars[int(pos)] for pos in crib_pos), alpha)

        for mode in MODES:
            tgt = target_key_at_cribs(c_crib, p_crib, mode, 1)
            res_all = (tgt[None, :] - ab_poly) % 26  # (676, 24)

            for p in range(1, 11):
                groups = p_groups[p]
                total_cnt = np.zeros(676, dtype=np.int32)
                key_vals = np.zeros((676, p), dtype=np.int32)
                for r, g_idx in enumerate(groups):
                    if len(g_idx) == 0:
                        continue
                    c_r, v_r = row_mode_counts(res_all[:, g_idx], off676)
                    total_cnt += c_r
                    key_vals[:, r] = v_r
                a3_tested += 676

                top_idx = int(total_cnt.argmax())
                top_score = int(total_cnt[top_idx])
                cur_p_best = a3_best_by_p.get(p)
                if cur_p_best is None or top_score >= cur_p_best.crib_score:
                    a_v = int(a_flat[top_idx])
                    b_v = int(b_flat[top_idx])
                    kw = key_vals[top_idx]
                    k_full = (a_v * (i_all ** 2) + b_v * i_all + kw[i_all % p]) % 26
                    pt = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                    ioc = index_of_coincidence(pt)
                    a3_best_ioc = max(a3_best_ioc, ioc)
                    kw_str = "".join(alpha[int(v)] for v in kw)
                    hit = Hit(
                        "A3",
                        top_score,
                        ioc,
                        f"{alpha_name}/{mode} p={p} a={a_v} b={b_v} key={kw_str}",
                        pt,
                    )
                    if cur_p_best is None or top_score > cur_p_best.crib_score or (
                        top_score == cur_p_best.crib_score and ioc > cur_p_best.ioc
                    ):
                        a3_best_by_p[p] = hit
                    if top_score > a3_best.crib_score or (
                        top_score == a3_best.crib_score and ioc > a3_best.ioc
                    ):
                        a3_best = hit

    if verbose:
        print(f"[Part A1] Quadratic+Affine: tested={a1_tested:,} best={a1_best.crib_score}/24 IoC={a1_best.ioc:.4f} ({a1_best.desc})")
        print(f"[Part A2] Cubic:            tested={a2_tested:,} best={a2_best.crib_score}/24 IoC={a2_best.ioc:.4f} ({a2_best.desc})")
        print(f"[Part A3] Quad+Periodic:    tested={a3_tested:,} solves best={a3_best.crib_score}/24 IoC={a3_best.ioc:.4f} ({a3_best.desc})")
        p_summary = ", ".join(f"p={p}:{a3_best_by_p[p].crib_score}" for p in range(1, 11))
        print(f"          A3 by period:     {p_summary}")

    return {
        "a1_tested": a1_tested,
        "a1_best": a1_best,
        "a1_best_ioc": a1_best_ioc,
        "a2_tested": a2_tested,
        "a2_best": a2_best,
        "a2_best_ioc": a2_best_ioc,
        "a3_tested": a3_tested,
        "a3_best": a3_best,
        "a3_best_by_p": a3_best_by_p,
        "a3_best_ioc": a3_best_ioc,
    }


# ---------------------------------------------------------------------------
# Part B: 2D Sculpture Coordinate Polynomial Keys
# ---------------------------------------------------------------------------

def run_part_b(
    ct: str,
    crib_chars: dict[int, str],
    r0: np.ndarray,
    c0: np.ndarray,
    r1: np.ndarray,
    c1: np.ndarray,
    verbose: bool = True,
) -> dict:
    crib_pos = np.array(sorted(crib_chars.keys()), dtype=np.int32)
    i_all = np.arange(len(ct), dtype=np.int32)
    a_grid, b_grid = np.meshgrid(np.arange(26, dtype=np.int32), np.arange(26, dtype=np.int32), indexing="ij")
    a_flat = a_grid.ravel()
    b_flat = b_grid.ravel()
    off676 = (np.arange(676, dtype=np.int32) * 26)[:, None]

    coord_sets = [("0idx", r0, c0), ("1idx", r1, c1)]

    # --- B1: 2D Bilinear K[i] = (a*r + b*c + d*r*c + e) mod 26 ---
    b1_tested = 0
    b1_best = Hit("B1", -1, 0.0, "", "")
    b1_best_ioc = 0.0

    # --- B2: 2D Quadratic K[i] = (a*r^2 + b*c^2 + d*r + e*c + f) mod 26 ---
    # Exact analytical optimization over all 26^5 = 11,881,376 polynomials per setting.
    b2_tested = 0
    b2_best = Hit("B2", -1, 0.0, "", "")
    b2_best_ioc = 0.0

    # --- B3: 2D Coordinate + Periodic Keyword (p = 2..8) ---
    b3_tested = 0
    b3_best = Hit("B3", -1, 0.0, "", "")
    b3_best_by_p: dict[int, Hit] = {}
    b3_best_ioc = 0.0

    p_groups: dict[int, list[np.ndarray]] = {
        p: [np.where(crib_pos % p == r)[0] for r in range(p)] for p in range(2, 9)
    }

    for coord_name, r_all, c_all in coord_sets:
        r_crib = r_all[crib_pos]
        c_crib = c_all[crib_pos]
        rc_crib = (r_crib * c_crib) % 26
        c2_crib = (c_crib * c_crib) % 26
        r2_crib = (r_crib * r_crib) % 26

        # Precompute (a*r + b*c) mod 26 on cribs: (676, 24)
        ab_rc_poly = (a_flat[:, None] * (r_crib % 26)[None, :] + b_flat[:, None] * (c_crib % 26)[None, :]) % 26
        # Precompute (b*c^2 + e*c) mod 26 on cribs: (676, 24)
        be_c2_poly = (a_flat[:, None] * c2_crib[None, :] + b_flat[:, None] * (c_crib % 26)[None, :]) % 26
        # Precompute (a*r^2 + b*c^2) mod 26 on cribs: (676, 24)
        ab_r2c2_poly = (a_flat[:, None] * r2_crib[None, :] + b_flat[:, None] * c2_crib[None, :]) % 26

        # Row masks on cribs for B2 (K4 cribs lie on 3 consecutive rows r_base, r_base+1, r_base+2)
        uniq_rows = sorted(set(int(v) for v in r_crib))
        assert len(uniq_rows) == 3 and uniq_rows[1] == uniq_rows[0] + 1 and uniq_rows[2] == uniq_rows[0] + 2
        r_base = uniq_rows[0]
        row_idx0 = np.where(r_crib == r_base)[0]
        row_idx1 = np.where(r_crib == r_base + 1)[0]
        row_idx2 = np.where(r_crib == r_base + 2)[0]

        for alpha_name, alpha in ALPHABETS.items():
            c_arr = encode_str(ct, alpha)
            c_crib_arr = c_arr[crib_pos]
            p_crib_arr = encode_str("".join(crib_chars[int(pos)] for pos in crib_pos), alpha)

            for mode in MODES:
                tgt = target_key_at_cribs(c_crib_arr, p_crib_arr, mode, 1)

                # --- B1: 2D Bilinear ---
                for d_v in range(26):
                    tgt_d = (tgt - d_v * rc_crib) % 26
                    res = (tgt_d[None, :] - ab_rc_poly) % 26
                    cnts, e_vals = row_mode_counts(res, off676)
                    b1_tested += 676 * 26

                    top_idx = int(cnts.argmax())
                    top_score = int(cnts[top_idx])
                    if top_score >= b1_best.crib_score:
                        a_v = int(a_flat[top_idx])
                        b_v = int(b_flat[top_idx])
                        e_v = int(e_vals[top_idx])
                        k_full = (a_v * r_all + b_v * c_all + d_v * r_all * c_all + e_v) % 26
                        pt = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                        ioc = index_of_coincidence(pt)
                        b1_best_ioc = max(b1_best_ioc, ioc)
                        if top_score > b1_best.crib_score or (
                            top_score == b1_best.crib_score and ioc > b1_best.ioc
                        ):
                            b1_best = Hit(
                                "B1",
                                top_score,
                                ioc,
                                f"{coord_name}/{alpha_name}/{mode} a={a_v} b={b_v} d={d_v} e={e_v}",
                                pt,
                            )

                # --- B2: 2D Quadratic (exact 26^5 via parity constraint v0 == v2 mod 2) ---
                res_c = (tgt[None, :] - be_c2_poly) % 26  # (676, 24)
                h0 = np.bincount((res_c[:, row_idx0] + off676).ravel(), minlength=676 * 26).reshape(676, 26)
                h1 = np.bincount((res_c[:, row_idx1] + off676).ravel(), minlength=676 * 26).reshape(676, 26)
                h2 = np.bincount((res_c[:, row_idx2] + off676).ravel(), minlength=676 * 26).reshape(676, 26)

                # v1 is unconstrained; v0 and v2 must share parity
                v1_best = h1.argmax(axis=1)
                c1_best = h1[np.arange(676), v1_best]

                e0_idx = h0[:, 0::2].argmax(axis=1)
                e2_idx = h2[:, 0::2].argmax(axis=1)
                even_sum = h0[np.arange(676), 2 * e0_idx] + h2[np.arange(676), 2 * e2_idx]

                o0_idx = h0[:, 1::2].argmax(axis=1)
                o2_idx = h2[:, 1::2].argmax(axis=1)
                odd_sum = h0[np.arange(676), 2 * o0_idx + 1] + h2[np.arange(676), 2 * o2_idx + 1]

                use_even = even_sum >= odd_sum
                total_b2 = c1_best + np.where(use_even, even_sum, odd_sum)
                b2_tested += 26 ** 5

                top_idx = int(total_b2.argmax())
                top_score = int(total_b2[top_idx])
                if top_score >= b2_best.crib_score:
                    b_v = int(a_flat[top_idx])
                    e_v = int(b_flat[top_idx])
                    v1 = int(v1_best[top_idx])
                    if use_even[top_idx]:
                        v0 = int(2 * e0_idx[top_idx])
                        v2 = int(2 * e2_idx[top_idx])
                    else:
                        v0 = int(2 * o0_idx[top_idx] + 1)
                        v2 = int(2 * o2_idx[top_idx] + 1)
                    s_even = (v2 - 2 * v1 + v0) % 26
                    assert s_even % 2 == 0
                    a_v = s_even // 2
                    d_v = (v1 - v0 - a_v * (2 * r_base + 1)) % 26
                    f_v = (v0 - a_v * r_base * r_base - d_v * r_base) % 26
                    k_full = (
                        a_v * (r_all * r_all)
                        + b_v * (c_all * c_all)
                        + d_v * r_all
                        + e_v * c_all
                        + f_v
                    ) % 26
                    pt = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                    assert check_cribs(pt)[0] == top_score or ct != K4_CIPHERTEXT
                    ioc = index_of_coincidence(pt)
                    b2_best_ioc = max(b2_best_ioc, ioc)
                    if top_score > b2_best.crib_score or (
                        top_score == b2_best.crib_score and ioc > b2_best.ioc
                    ):
                        b2_best = Hit(
                            "B2",
                            top_score,
                            ioc,
                            f"{coord_name}/{alpha_name}/{mode} a={a_v} b={b_v} d={d_v} e={e_v} f={f_v}",
                            pt,
                        )

                # --- B3: 2D (Linear & Pure-Quadratic) + Periodic Keyword (p = 2..8) ---
                for fam_name, poly_mat, term_fn in (
                    ("lin", ab_rc_poly, lambda av, bv, ra, ca: av * ra + bv * ca),
                    ("sq", ab_r2c2_poly, lambda av, bv, ra, ca: av * ra * ra + bv * ca * ca),
                ):
                    res_p = (tgt[None, :] - poly_mat) % 26
                    for p in range(2, 9):
                        groups = p_groups[p]
                        total_cnt = np.zeros(676, dtype=np.int32)
                        key_vals = np.zeros((676, p), dtype=np.int32)
                        for r, g_idx in enumerate(groups):
                            if len(g_idx) == 0:
                                continue
                            c_r, v_r = row_mode_counts(res_p[:, g_idx], off676)
                            total_cnt += c_r
                            key_vals[:, r] = v_r
                        b3_tested += 676

                        top_idx = int(total_cnt.argmax())
                        top_score = int(total_cnt[top_idx])
                        cur_p = b3_best_by_p.get(p)
                        if cur_p is None or top_score >= cur_p.crib_score:
                            a_v = int(a_flat[top_idx])
                            b_v = int(b_flat[top_idx])
                            kw = key_vals[top_idx]
                            k_full = (term_fn(a_v, b_v, r_all, c_all) + kw[i_all % p]) % 26
                            pt = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                            ioc = index_of_coincidence(pt)
                            b3_best_ioc = max(b3_best_ioc, ioc)
                            kw_str = "".join(alpha[int(v)] for v in kw)
                            hit = Hit(
                                "B3",
                                top_score,
                                ioc,
                                f"{coord_name}/{fam_name}/{alpha_name}/{mode} p={p} a={a_v} b={b_v} key={kw_str}",
                                pt,
                            )
                            if cur_p is None or top_score > cur_p.crib_score or (
                                top_score == cur_p.crib_score and ioc > cur_p.ioc
                            ):
                                b3_best_by_p[p] = hit
                            if top_score > b3_best.crib_score or (
                                top_score == b3_best.crib_score and ioc > b3_best.ioc
                            ):
                                b3_best = hit

    if verbose:
        print(f"[Part B1] 2D Bilinear:      tested={b1_tested:,} best={b1_best.crib_score}/24 IoC={b1_best.ioc:.4f} ({b1_best.desc})")
        print(f"[Part B2] 2D Quadratic:     tested={b2_tested:,} best={b2_best.crib_score}/24 IoC={b2_best.ioc:.4f} ({b2_best.desc})")
        print(f"[Part B3] 2D+Periodic:      tested={b3_tested:,} solves best={b3_best.crib_score}/24 IoC={b3_best.ioc:.4f} ({b3_best.desc})")
        p_summary = ", ".join(f"p={p}:{b3_best_by_p[p].crib_score}" for p in range(2, 9))
        print(f"          B3 by period:     {p_summary}")

    return {
        "b1_tested": b1_tested,
        "b1_best": b1_best,
        "b1_best_ioc": b1_best_ioc,
        "b2_tested": b2_tested,
        "b2_best": b2_best,
        "b2_best_ioc": b2_best_ioc,
        "b3_tested": b3_tested,
        "b3_best": b3_best,
        "b3_best_by_p": b3_best_by_p,
        "b3_best_ioc": b3_best_ioc,
    }


# ---------------------------------------------------------------------------
# Part C: Transposition x Linear/Quadratic Position Key
# ---------------------------------------------------------------------------

def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for out_i, in_i in enumerate(perm):
        inv[in_i] = out_i
    return inv


def columnar_perm(n: int, width: int, col_order: tuple[int, ...]) -> list[int]:
    """Forward columnar transposition: out[k] = in[perm[k]]."""
    rows = (n + width - 1) // width
    perm: list[int] = []
    for col in col_order:
        for r in range(rows):
            idx = r * width + col
            if idx < n:
                perm.append(idx)
    return perm


def ragged_rot_perm(n: int, width: int, cw: bool = True) -> list[int]:
    """K3-style 90-degree grid rotation read (ragged, no padding)."""
    rows = (n + width - 1) // width
    perm: list[int] = []
    if cw:
        # Read columns left-to-right, bottom-to-top
        for col in range(width):
            for r in range(rows - 1, -1, -1):
                idx = r * width + col
                if idx < n:
                    perm.append(idx)
    else:
        # Read columns right-to-left, top-to-bottom
        for col in range(width - 1, -1, -1):
            for r in range(rows):
                idx = r * width + col
                if idx < n:
                    perm.append(idx)
    return perm


def build_transpositions(n: int = N) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build ~1,780 unique transpositions: w=2..6 columnar (fwd/inv) + K3 rot + reverse."""
    seen: set[tuple[int, ...]] = set()
    perms: list[tuple[str, np.ndarray, np.ndarray]] = []

    def add_perm(name: str, p: list[int]) -> None:
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            inv = invert_perm(p)
            perms.append((name, np.array(p, dtype=np.int32), np.array(inv, dtype=np.int32)))

    # 1. Columnar w = 2..6 (872 orders x fwd/inv)
    for w in range(2, 7):
        for order in permutations(range(w)):
            p = columnar_perm(n, w, order)
            tag = "".join(str(x) for x in order)
            add_perm(f"col{w}_{tag}_fwd", p)
            add_perm(f"col{w}_{tag}_inv", invert_perm(p))

    # 2. Reverse
    add_perm("reverse", list(range(n - 1, -1, -1)))

    # 3. K3-style 90-degree rotations (CW/CCW + double-rot) across widths
    for w in (7, 8, 9, 10, 11, 12, 13, 14, 16, 24, 31):
        cw = ragged_rot_perm(n, w, cw=True)
        ccw = ragged_rot_perm(n, w, cw=False)
        add_perm(f"rot{w}_cw", cw)
        add_perm(f"rot{w}_ccw", ccw)
        # Double K3-style rotation
        cw2 = [cw[i] for i in cw]
        add_perm(f"rot{w}_cw2", cw2)

    return perms


def run_part_c(
    ct: str,
    crib_chars: dict[int, str],
    verbose: bool = True,
) -> dict:
    crib_pos = np.array(sorted(crib_chars.keys()), dtype=np.int32)
    i_all = np.arange(len(ct), dtype=np.int32)
    i_crib = crib_pos
    i2_crib = (i_crib * i_crib) % 26

    a_grid, b_grid = np.meshgrid(np.arange(26, dtype=np.int32), np.arange(26, dtype=np.int32), indexing="ij")
    a_flat = a_grid.ravel()
    b_flat = b_grid.ravel()
    ab_poly_orig = (a_flat[:, None] * i2_crib[None, :] + b_flat[:, None] * (i_crib % 26)[None, :]) % 26
    off676 = (np.arange(676, dtype=np.int32) * 26)[:, None]

    perms = build_transpositions(len(ct))
    num_perms = len(perms)

    # Pre-encode ciphertext and cribs per alphabet
    alpha_data: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for alpha_name, alpha in ALPHABETS.items():
        c_arr = encode_str(ct, alpha)
        p_crib = encode_str("".join(crib_chars[int(pos)] for pos in crib_pos), alpha)
        alpha_data.append((alpha_name, alpha, c_arr, p_crib))

    c_tested = 0
    lin_best = Hit("C_lin", -1, 0.0, "", "")
    quad_best = Hit("C_quad", -1, 0.0, "", "")
    c_best_ioc = 0.0

    for perm_name, t_fwd, t_inv in perms:
        k_pos = t_inv[crib_pos]  # Ciphertext positions holding crib plaintext letters
        k2_pos = (k_pos * k_pos) % 26
        ab_poly_trans = (a_flat[:, None] * k2_pos[None, :] + b_flat[:, None] * (k_pos % 26)[None, :]) % 26

        for alpha_name, alpha, c_arr, p_crib in alpha_data:
            c_at_k = c_arr[k_pos]  # C[T_inv[i]] for i in crib_pos

            for mode in MODES:
                tgt = target_key_at_cribs(c_at_k, p_crib, mode, 1)

                # Order 1: Poly -> Trans (key evaluated at original i)
                res_pt = (tgt[None, :] - ab_poly_orig) % 26
                cnts_pt, cvals_pt = row_mode_counts(res_pt, off676)
                c_tested += 676 * 26

                # Linear subset is indices 0..25 (where a == 0)
                lin_idx = int(cnts_pt[:26].argmax())
                lin_sc = int(cnts_pt[lin_idx])
                if lin_sc >= lin_best.crib_score:
                    b_v = int(b_flat[lin_idx])
                    c_v = int(cvals_pt[lin_idx])
                    x_arr = c_arr[t_inv]
                    k_full = (b_v * i_all + c_v) % 26
                    pt = decrypt_with_key(x_arr, k_full, alpha, mode, 1)
                    ioc = index_of_coincidence(pt)
                    c_best_ioc = max(c_best_ioc, ioc)
                    if lin_sc > lin_best.crib_score or (lin_sc == lin_best.crib_score and ioc > lin_best.ioc):
                        lin_best = Hit("C_lin", lin_sc, ioc, f"Poly->Trans {perm_name} {alpha_name}/{mode} b={b_v} c={c_v}", pt)

                q_idx = int(cnts_pt.argmax())
                q_sc = int(cnts_pt[q_idx])
                if q_sc >= quad_best.crib_score:
                    a_v = int(a_flat[q_idx])
                    b_v = int(b_flat[q_idx])
                    c_v = int(cvals_pt[q_idx])
                    x_arr = c_arr[t_inv]
                    k_full = (a_v * (i_all ** 2) + b_v * i_all + c_v) % 26
                    pt = decrypt_with_key(x_arr, k_full, alpha, mode, 1)
                    ioc = index_of_coincidence(pt)
                    c_best_ioc = max(c_best_ioc, ioc)
                    if q_sc > quad_best.crib_score or (q_sc == quad_best.crib_score and ioc > quad_best.ioc):
                        quad_best = Hit("C_quad", q_sc, ioc, f"Poly->Trans {perm_name} {alpha_name}/{mode} a={a_v} b={b_v} c={c_v}", pt)

                # Order 2: Trans -> Poly (key evaluated at transposed k = T_inv[i])
                res_tp = (tgt[None, :] - ab_poly_trans) % 26
                cnts_tp, cvals_tp = row_mode_counts(res_tp, off676)
                c_tested += 676 * 26

                lin_idx = int(cnts_tp[:26].argmax())
                lin_sc = int(cnts_tp[lin_idx])
                if lin_sc >= lin_best.crib_score:
                    b_v = int(b_flat[lin_idx])
                    c_v = int(cvals_tp[lin_idx])
                    k_full = (b_v * i_all + c_v) % 26
                    x_str = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                    pt = "".join(x_str[int(idx)] for idx in t_inv)
                    ioc = index_of_coincidence(pt)
                    c_best_ioc = max(c_best_ioc, ioc)
                    if lin_sc > lin_best.crib_score or (lin_sc == lin_best.crib_score and ioc > lin_best.ioc):
                        lin_best = Hit("C_lin", lin_sc, ioc, f"Trans->Poly {perm_name} {alpha_name}/{mode} b={b_v} c={c_v}", pt)

                q_idx = int(cnts_tp.argmax())
                q_sc = int(cnts_tp[q_idx])
                if q_sc >= quad_best.crib_score:
                    a_v = int(a_flat[q_idx])
                    b_v = int(b_flat[q_idx])
                    c_v = int(cvals_tp[q_idx])
                    k_full = (a_v * (i_all ** 2) + b_v * i_all + c_v) % 26
                    x_str = decrypt_with_key(c_arr, k_full, alpha, mode, 1)
                    pt = "".join(x_str[int(idx)] for idx in t_inv)
                    ioc = index_of_coincidence(pt)
                    c_best_ioc = max(c_best_ioc, ioc)
                    if q_sc > quad_best.crib_score or (q_sc == quad_best.crib_score and ioc > quad_best.ioc):
                        quad_best = Hit("C_quad", q_sc, ioc, f"Trans->Poly {perm_name} {alpha_name}/{mode} a={a_v} b={b_v} c={c_v}", pt)

    if verbose:
        print(f"[Part C]  Trans x Poly ({num_perms} perms): tested={c_tested:,}")
        print(f"          Linear best:      {lin_best.crib_score}/24 IoC={lin_best.ioc:.4f} ({lin_best.desc})")
        print(f"          Quadratic best:   {quad_best.crib_score}/24 IoC={quad_best.ioc:.4f} ({quad_best.desc})")

    return {
        "num_perms": num_perms,
        "c_tested": c_tested,
        "lin_best": lin_best,
        "quad_best": quad_best,
        "c_best_ioc": c_best_ioc,
    }


# ---------------------------------------------------------------------------
# Synthetic Self-Tests
# ---------------------------------------------------------------------------

def run_self_tests(r0: np.ndarray, c0: np.ndarray, r1: np.ndarray, c1: np.ndarray) -> None:
    """Verify that (1) Quadratic+Periodic (a=7,b=11,p=5) and (2) 2D Bilinear (a=3,b=5,d=7,e=13) recover 24/24."""
    # Construct a synthetic 97-char plaintext containing the exact 24 official cribs
    base = list("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGSANDTHEBERLINWALLFELLINNOVEMBERNINETEENEIGHTYNINEKRYPTOSKFOURX")
    assert len(base) == N
    for idx, ch in CRIB_CHARS.items():
        base[idx] = ch
    synth_pt = "".join(base)
    assert check_cribs(synth_pt) == (24, 24)

    i_all = np.arange(N, dtype=np.int32)
    alpha = KRYPTOS_ALPHABET
    p_arr = encode_str(synth_pt, alpha)

    # Self-test 1: Quadratic + Periodic (a=7, b=11, p=5, key="CLOCK") under KRYPTOS/vig
    kw_str = "CLOCK"
    kw_arr = encode_str(kw_str, alpha)
    k1 = (7 * (i_all ** 2) + 11 * i_all + kw_arr[i_all % 5]) % 26
    ct1 = encrypt_with_key(p_arr, k1, alpha, "vig", 1)
    res1 = run_part_a(ct1, CRIB_CHARS, verbose=False)
    hit1 = res1["a3_best_by_p"][5]
    assert hit1.crib_score == 24, f"Self-test 1 failed: got {hit1.crib_score}/24"
    assert hit1.plaintext == synth_pt, "Self-test 1 plaintext mismatch"

    # Self-test 2: 2D Sculpture Bilinear (a=3, b=5, d=7, e=13) under STD/beau (0-indexed coords)
    p_std = encode_str(synth_pt, STD_ALPHABET)
    k2 = (3 * r0 + 5 * c0 + 7 * r0 * c0 + 13) % 26
    ct2 = encrypt_with_key(p_std, k2, STD_ALPHABET, "beau", 1)
    res2 = run_part_b(ct2, CRIB_CHARS, r0, c0, r1, c1, verbose=False)
    hit2 = res2["b1_best"]
    assert hit2.crib_score == 24, f"Self-test 2 failed: got {hit2.crib_score}/24"
    assert hit2.plaintext == synth_pt, "Self-test 2 plaintext mismatch"

    print(f"[Self-Test 1] PASS: Quadratic+Periodic (a=7, b=11, p=5) -> {hit1.crib_score}/24 ({hit1.desc})")
    print(f"[Self-Test 2] PASS: 2D Sculpture Bilinear (a=3, b=5, d=7, e=13) -> {hit2.crib_score}/24 ({hit2.desc})")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H97: Position-Polynomial & Affine-Index Keying ===")
    r0, c0, r1, c1 = get_k4_sculpture_coords()

    run_self_tests(r0, c0, r1, c1)
    t_self = time.perf_counter()
    print(f"Self-tests completed in {t_self - t0:.2f}s\n")

    res_a = run_part_a(K4_CIPHERTEXT, CRIB_CHARS, verbose=True)
    res_b = run_part_b(K4_CIPHERTEXT, CRIB_CHARS, r0, c0, r1, c1, verbose=True)
    res_c = run_part_c(K4_CIPHERTEXT, CRIB_CHARS, verbose=True)

    total_tested = (
        res_a["a1_tested"]
        + res_a["a2_tested"]
        + res_a["a3_tested"]
        + res_b["b1_tested"]
        + res_b["b2_tested"]
        + res_b["b3_tested"]
        + res_c["c_tested"]
    )
    all_hits = [
        res_a["a1_best"],
        res_a["a2_best"],
        res_a["a3_best"],
        res_b["b1_best"],
        res_b["b2_best"],
        res_b["b3_best"],
        res_c["lin_best"],
        res_c["quad_best"],
    ]
    non_periodic_hits = [
        res_a["a1_best"],
        res_a["a2_best"],
        res_b["b1_best"],
        res_b["b2_best"],
        res_c["lin_best"],
        res_c["quad_best"],
    ]
    overall_best = max(all_hits, key=lambda h: (h.crib_score, h.ioc))
    non_per_best = max(non_periodic_hits, key=lambda h: (h.crib_score, h.ioc))
    best_ioc = max(
        res_a["a1_best_ioc"],
        res_a["a2_best_ioc"],
        res_a["a3_best_ioc"],
        res_b["b1_best_ioc"],
        res_b["b2_best_ioc"],
        res_b["b3_best_ioc"],
        res_c["c_best_ioc"],
    )

    elapsed = time.perf_counter() - t0
    print("\n=== H97 Summary ===")
    print(f"Total configs tested:      {total_tested:,}")
    print(f"Overall crib_best:         {overall_best.crib_score}/24 ({overall_best.part}: {overall_best.desc})")
    print(f"  Plaintext:               {overall_best.plaintext}")
    print(f"Non-periodic crib_best:    {non_per_best.crib_score}/24 ({non_per_best.part}: {non_per_best.desc})")
    print(f"  Plaintext:               {non_per_best.plaintext}")
    print(f"Best IoC among top hits:   {best_ioc:.4f}")
    print(f"Elapsed:                   {elapsed:.2f}s")


if __name__ == "__main__":
    main()
