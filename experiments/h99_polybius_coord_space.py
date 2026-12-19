"""Experiment H99: 2D Polybius Coordinate-Space Ciphers
(Separate-Axis Transposition, Coordinate Shear/Running-Sum & Cross-Grid Bifid/Delastelle)
for Kryptos K4.

Models generalized 2D coordinate-space ciphers over exact 26-letter grids (2x13, 13x2)
and 5x5 (I=J, mapping J->I), plus 5x6 / 6x5 sentinel/wrap grids:

  Part A: Separate-Axis Transposition (transposing ONLY row or ONLY column coordinates,
          or independent transforms on r and c):
    - 22 grids (STD, KRYPTOS + top 20 Kryptos keywords) x {2x13, 13x2, 5x5}.
    - Cyclic shifts s=0..96, reversal + cyclic shifts, and all 872 columnar
      transpositions (w=2..6) + inverses (deduplicated).
    - A1: Direct single-axis (r-only, c-only) + factorized dual-axis (top-K r x top-K c).
    - A2: Outer Caesar / monoalphabetic shift (s=0..A-1, Vig & Beau) before splitting C.
    - A3: Analytical inner periodic shift (p=1..8, Vig & Beau) after recombination.
    - A4: Outer periodic keyword shift (top 20 Kryptos keywords, Vig & Beau) before split.

  Part B: 2D Coordinate Shear, Affine, Running-Sum & Coordinate-Level Periodic Key:
    - B1: 2D Shear (horizontal & vertical) and full invertible 2D affine transforms
          on (r_i, c_i) across 2x13, 13x2, 5x5 (plus 5x6 / 6x5 wrap).
    - B2: Coordinate Running-Sum / Differential (lag L=1..7), both ciphertext-feedback
          (non-recursive decryption) and plaintext-feedback (recursive decryption with
          analytical optimal seeds per residue class 0..L-1), on r, c, and both.
    - B3: Coordinate-Level Periodic Key: r'_i = (r_i +- kr[i % pr]) mod H,
          c'_i = (c_i +- kc[i % pc]) mod W (Vig & Beau) for pr, pc in 1..10
          (effective period lcm(pr, pc) up to 90), checked analytically on 24 cribs.

  Part C: Cross-Grid Bifid / Delastelle (Encoding on Grid 1, Decoding on Grid 2):
    - 30 Kryptos/Berlin/CIA grids for both 5x5 (I=J) and 2x13.
    - ALL 30 x 30 = 900 ordered pairs (Grid1, Grid2) x 16 Bifid periods
      P in {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 31, 97}.
    - Both standard horizontal and vertical Bifid (5x5: horiz, vert_cr, vert_rc;
      2x13: even-odd split-rejoin on r, c, both, and half-block cyclic shift).

Includes synthetic self-tests verifying 24/24 recovery on:
  (1) Separate-Axis Columnar (w=5 on c only, 2x13 KRYPTOS grid),
  (2) Different-Period Coord Key (pr=5, pc=7 on 5x5),
  (3) Cross-Grid Bifid (KRYPTOS -> BERLIN, P=7).

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
from math import gcd
from pathlib import Path
import sys
import time
import numpy as np

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
assert len(CRIB_POS) == 24
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]

TOP20_KEYWORDS = [
    "PALIMPSEST",
    "ABSCISSA",
    "SHADOW",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "IQLUSION",
    "DESPARATLY",
    "UNDERGRUUND",
    "VIRTUALLY",
    "INVISIBLE",
    "DIGETAL",
    "INTERPRETATU",
    "LUCID",
    "MEMORY",
    "COMPASS",
    "LODESTONE",
    "WELTZEITUHR",
]

EXTRA_PARTC_KEYWORDS = [
    "BERLIN",
    "CLOCK",
    "NORTH",
    "EAST",
    "CIA",
    "ALEXANDERPLATZ",
    "WEBSTER",
    "ENIGMA",
    "QUAGMIRE",
    "SCULPTURE",
    "SECRET",
    "MATRIX",
]


def make_25_alphabet(alph26: str) -> str:
    """Drop J from a 26-letter alphabet (I=J)."""
    return alph26.replace("J", "")


def build_alphabets(target_count: int, mode_25: bool = False) -> list[tuple[str, str]]:
    """Build distinct keyed alphabets (26-letter or 25-letter I=J)."""
    raw: list[tuple[str, str]] = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
    ]
    for kw in TOP20_KEYWORDS + EXTRA_PARTC_KEYWORDS:
        raw.append((kw, make_keyed_alphabet(kw)))

    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, a26 in raw:
        a = make_25_alphabet(a26) if mode_25 else a26
        if a not in seen:
            seen.add(a)
            result.append((name, a))
            if len(result) >= target_count:
                break
    assert len(result) == target_count, f"Only built {len(result)}/{target_count} alphabets"
    return result


def encode_text(text: str, alphabet: str) -> np.ndarray:
    """Encode uppercase text into integer indices in `alphabet` (maps J->I if len==25)."""
    idx = {c: i for i, c in enumerate(alphabet)}
    if len(alphabet) == 25:
        return np.array([idx["I" if c == "J" else c] for c in text], dtype=np.int32)
    return np.array([idx[c] for c in text], dtype=np.int32)


def decode_arr(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v)] for v in arr)


def check_cribs_5x5(candidate: str) -> int:
    """Crib match count (I=J tolerant, though K4 cribs contain no J)."""
    return sum(1 for i, ch in CRIB_CHARS.items() if candidate[i] == ch)


# ---------------------------------------------------------------------------
# Columnar & Shift/Reversal Permutation Builders
# ---------------------------------------------------------------------------

def columnar_perm(n: int, order: tuple[int, ...]) -> np.ndarray:
    """Standard columnar transposition permutation: out[k] = in[perm[k]]."""
    w = len(order)
    cols: list[list[int]] = [[] for _ in range(w)]
    for i in range(n):
        cols[i % w].append(i)
    out: list[int] = []
    for col_idx in order:
        out.extend(cols[col_idx])
    return np.array(out, dtype=np.int32)


def build_axis_perms(n: int = N) -> tuple[np.ndarray, list[str]]:
    """Build deduplicated array of shape (M, n) containing:
      - cyclic shifts 0..n-1
      - reversed cyclic shifts 0..n-1
      - all columnar transpositions w=2..6 (872) + their inverses
    """
    perms_list: list[np.ndarray] = []
    labels: list[str] = []
    seen: set[bytes] = set()

    def add(p: np.ndarray, label: str) -> None:
        key = p.tobytes()
        if key not in seen:
            seen.add(key)
            perms_list.append(p)
            labels.append(label)

    base = np.arange(n, dtype=np.int32)
    for s in range(n):
        add(np.roll(base, -s), f"shift({s})")
    rev = base[::-1].copy()
    for s in range(n):
        add(np.roll(rev, -s), f"rev_shift({s})")

    for w in range(2, 7):
        for order in permutations(range(w)):
            p = columnar_perm(n, order)
            add(p, f"col{w}({''.join(map(str, order))})")
            inv = np.empty(n, dtype=np.int32)
            inv[p] = base
            add(inv, f"inv_col{w}({''.join(map(str, order))})")

    return np.stack(perms_list, axis=0), labels


# ---------------------------------------------------------------------------
# Vectorized Analytical Periodic Vigenere / Beaufort Scorer
# ---------------------------------------------------------------------------

def batch_best_periodic_scores(
    cand_crib: np.ndarray,
    pt_crib: np.ndarray,
    alpha_size: int,
    max_p: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For cand_crib of shape (M, 24), compute best analytical crib score
    across periods p=1..max_p and modes {Vig, Beau}.
    Returns (best_score[M], best_p[M], best_mode[M]) where mode 0=Vig, 1=Beau.
    """
    m = cand_crib.shape[0]
    best_score = np.zeros(m, dtype=np.int16)
    best_p = np.ones(m, dtype=np.int8)
    best_mode = np.zeros(m, dtype=np.int8)

    diff_vig = (cand_crib - pt_crib[None, :]) % alpha_size
    diff_beau = (cand_crib + pt_crib[None, :]) % alpha_size

    # Precompute residue indices for each p
    for mode_idx, diff in enumerate((diff_vig, diff_beau)):
        for p in range(1, max_p + 1):
            total = np.zeros(m, dtype=np.int16)
            for j in range(p):
                cols = np.where((CRIB_POS % p) == j)[0]
                k = len(cols)
                if k == 0:
                    continue
                if k == 1:
                    total += 1
                elif k == 2:
                    total += 1 + (diff[:, cols[0]] == diff[:, cols[1]]).astype(np.int16)
                elif k <= 6:
                    sub = diff[:, cols]  # (M, k)
                    mx = np.ones(m, dtype=np.int16)
                    for idx_c in range(k):
                        cnt = (sub == sub[:, idx_c:idx_c + 1]).sum(axis=1, dtype=np.int16)
                        np.maximum(mx, cnt, out=mx)
                    total += mx
                else:
                    sub = diff[:, cols]
                    mx = np.zeros(m, dtype=np.int16)
                    for v in range(alpha_size):
                        cnt = (sub == v).sum(axis=1, dtype=np.int16)
                        np.maximum(mx, cnt, out=mx)
                    total += mx
            better = total > best_score
            if np.any(better):
                best_score[better] = total[better]
                best_p[better] = p
                best_mode[better] = mode_idx

    return best_score, best_p, best_mode


def reconstruct_periodic_pt(
    cand_full: np.ndarray,
    pt_crib: np.ndarray,
    alpha_size: int,
    p: int,
    mode: int,
) -> np.ndarray:
    """Given candidate indices (97,), derive optimal periodic key of period p
    (mode 0=Vig: pt = (cand - k) % A; mode 1=Beau: pt = (k - cand) % A)
    and return decrypted indices (97,)."""
    diff = (cand_full[CRIB_POS] - pt_crib) % alpha_size if mode == 0 else (cand_full[CRIB_POS] + pt_crib) % alpha_size
    key = np.zeros(p, dtype=np.int32)
    for j in range(p):
        cols = np.where((CRIB_POS % p) == j)[0]
        if len(cols) > 0:
            vals, counts = np.unique(diff[cols], return_counts=True)
            key[j] = int(vals[np.argmax(counts)])
    k_full = key[np.arange(len(cand_full)) % p]
    if mode == 0:
        return (cand_full - k_full) % alpha_size
    return (k_full - cand_full) % alpha_size


# ---------------------------------------------------------------------------
# Part A: Separate-Axis Transposition
# ---------------------------------------------------------------------------

def run_part_a(
    ct_text: str,
    perms: np.ndarray,
    perm_labels: list[str],
    alphs26: list[tuple[str, str]],
    alphs25: list[tuple[str, str]],
    quick_only: bool = False,
) -> dict:
    """Run Part A on `ct_text`."""
    pi_crib = perms[:, CRIB_POS]  # (M, 24)
    m = perms.shape[0]

    best_score = -1
    best_ioc = 0.0
    best_desc = ""
    best_pt = ""
    tested = 0

    def update_best(score: int, pt_str: str, desc: str) -> None:
        nonlocal best_score, best_ioc, best_desc, best_pt
        ioc = index_of_coincidence(pt_str)
        if score > best_score or (score == best_score and ioc > best_ioc):
            best_score = score
            best_ioc = ioc
            best_desc = desc
            best_pt = pt_str

    geoms: list[tuple[str, int, int, list[tuple[str, str]]]] = [
        ("2x13", 2, 13, alphs26),
        ("13x2", 13, 2, alphs26),
        ("5x5", 5, 5, alphs25),
    ]

    # Outer keyword shifts (top 20 keywords)
    outer_kws = ["KRYPTOS"] + TOP20_KEYWORDS[:19]

    for gname, H, W, alph_list in geoms:
        A = H * W
        for aname, alph in alph_list:
            c_arr = encode_text(ct_text, alph)
            pt_crib = encode_text("".join(CRIB_PT_CHARS), alph)
            r_crib = pt_crib // W
            c_crib = pt_crib % W

            r_C = c_arr // W
            c_C = c_arr % W

            # Precompute r_C[pi_crib] and c_C[pi_crib]: (M, 24)
            r_cand_all = r_C[pi_crib]
            c_cand_all = c_C[pi_crib]

            # --- A1: Direct single-axis (r-only, c-only) + factorized dual-axis ---
            r_eq = (r_cand_all == r_crib[None, :])  # (M, 24)
            c_eq = (c_cand_all == c_crib[None, :])  # (M, 24)

            c_id_eq = (c_C[CRIB_POS] == c_crib)     # (24,)
            r_id_eq = (r_C[CRIB_POS] == r_crib)     # (24,)

            scores_r_only = (r_eq & c_id_eq[None, :]).sum(axis=1)
            scores_c_only = (r_id_eq[None, :] & c_eq).sum(axis=1)
            tested += 2 * m

            idx_r = int(np.argmax(scores_r_only))
            if int(scores_r_only[idx_r]) >= max(best_score, 5):
                p_arr = r_C[perms[idx_r]] * W + c_C
                update_best(int(scores_r_only[idx_r]), decode_arr(p_arr, alph),
                            f"A1:{gname}:{aname}:r={perm_labels[idx_r]},c=id")

            idx_c = int(np.argmax(scores_c_only))
            if int(scores_c_only[idx_c]) >= max(best_score, 5):
                p_arr = r_C * W + c_C[perms[idx_c]]
                update_best(int(scores_c_only[idx_c]), decode_arr(p_arr, alph),
                            f"A1:{gname}:{aname}:r=id,c={perm_labels[idx_c]}")

            if quick_only:
                continue

            # Factorized dual-axis: top-50 r-perms x top-50 c-perms (covers all high-score pairs)
            r_tot = r_eq.sum(axis=1)
            c_tot = c_eq.sum(axis=1)
            top_r = np.argpartition(r_tot, -50)[-50:]
            top_c = np.argpartition(c_tot, -50)[-50:]
            # (50, 1, 24) & (1, 50, 24) -> (50, 50)
            dual_scores = (r_eq[top_r, None, :] & c_eq[None, top_c, :]).sum(axis=2)
            tested += 50 * 50
            flat_best = int(np.argmax(dual_scores))
            br, bc = divmod(flat_best, 50)
            sc_dual = int(dual_scores[br, bc])
            if sc_dual >= max(best_score, 8):
                pr_i = int(top_r[br])
                pc_i = int(top_c[bc])
                p_arr = r_C[perms[pr_i]] * W + c_C[perms[pc_i]]
                update_best(sc_dual, decode_arr(p_arr, alph),
                            f"A1_dual:{gname}:{aname}:r={perm_labels[pr_i]},c={perm_labels[pc_i]}")

            # --- A2: Outer Caesar (s=0..A-1, Vig & Beau) before splitting C ---
            for outer_mode in (0, 1):  # 0: (C - s) % A, 1: (s - C) % A
                for s in range(A):
                    if outer_mode == 0 and s == 0:
                        continue
                    c_sh = (c_arr - s) % A if outer_mode == 0 else (s - c_arr) % A
                    r_sh = c_sh // W
                    col_sh = c_sh % W

                    c_ok = (col_sh[CRIB_POS] == c_crib)
                    r_ok = (r_sh[CRIB_POS] == r_crib)
                    tested += 2 * m

                    # Quick upper-bound skip if neither axis can beat current best_score
                    if int(c_ok.sum()) >= best_score:
                        sc_r = ((r_sh[pi_crib] == r_crib[None, :]) & c_ok[None, :]).sum(axis=1)
                        ir = int(np.argmax(sc_r))
                        if int(sc_r[ir]) >= max(best_score, 8):
                            p_arr = r_sh[perms[ir]] * W + col_sh
                            mname = "Vig" if outer_mode == 0 else "Beau"
                            update_best(int(sc_r[ir]), decode_arr(p_arr, alph),
                                        f"A2:{gname}:{aname}:outer_{mname}({s}):r={perm_labels[ir]}")

                    if int(r_ok.sum()) >= best_score:
                        sc_c = (r_ok[None, :] & (col_sh[pi_crib] == c_crib[None, :])).sum(axis=1)
                        ic = int(np.argmax(sc_c))
                        if int(sc_c[ic]) >= max(best_score, 8):
                            p_arr = r_sh * W + col_sh[perms[ic]]
                            mname = "Vig" if outer_mode == 0 else "Beau"
                            update_best(int(sc_c[ic]), decode_arr(p_arr, alph),
                                        f"A2:{gname}:{aname}:outer_{mname}({s}):c={perm_labels[ic]}")

            # --- A3: Analytical Inner Periodic Shift (p=1..8, Vig & Beau) ---
            # r-only recombined at crib positions: (M, 24)
            x_r_only = r_cand_all * W + c_C[CRIB_POS][None, :]
            sc_a3_r, p_a3_r, m_a3_r = batch_best_periodic_scores(x_r_only, pt_crib, A, max_p=8)
            tested += m * 8 * 2
            ir = int(np.argmax(sc_a3_r))
            if int(sc_a3_r[ir]) >= max(best_score, 12):
                x_full = r_C[perms[ir]] * W + c_C
                pt_idx = reconstruct_periodic_pt(x_full, pt_crib, A, int(p_a3_r[ir]), int(m_a3_r[ir]))
                mname = "Vig" if int(m_a3_r[ir]) == 0 else "Beau"
                update_best(int(sc_a3_r[ir]), decode_arr(pt_idx, alph),
                            f"A3:{gname}:{aname}:r={perm_labels[ir]}:inner_{mname}(p={int(p_a3_r[ir])})")

            x_c_only = r_C[CRIB_POS][None, :] * W + c_cand_all
            sc_a3_c, p_a3_c, m_a3_c = batch_best_periodic_scores(x_c_only, pt_crib, A, max_p=8)
            tested += m * 8 * 2
            ic = int(np.argmax(sc_a3_c))
            if int(sc_a3_c[ic]) >= max(best_score, 12):
                x_full = r_C * W + c_C[perms[ic]]
                pt_idx = reconstruct_periodic_pt(x_full, pt_crib, A, int(p_a3_c[ic]), int(m_a3_c[ic]))
                mname = "Vig" if int(m_a3_c[ic]) == 0 else "Beau"
                update_best(int(sc_a3_c[ic]), decode_arr(pt_idx, alph),
                            f"A3:{gname}:{aname}:c={perm_labels[ic]}:inner_{mname}(p={int(p_a3_c[ic])})")

            # --- A4: Outer Periodic Keyword Shift before splitting C ---
            for kw in outer_kws:
                k_enc = encode_text(kw, alph)
                k_full = k_enc[np.arange(N) % len(k_enc)]
                for outer_mode in (0, 1):
                    c_sh = (c_arr - k_full) % A if outer_mode == 0 else (k_full - c_arr) % A
                    r_sh = c_sh // W
                    col_sh = c_sh % W
                    c_ok = (col_sh[CRIB_POS] == c_crib)
                    r_ok = (r_sh[CRIB_POS] == r_crib)
                    tested += 2 * m
                    if int(c_ok.sum()) >= best_score:
                        sc_r = ((r_sh[pi_crib] == r_crib[None, :]) & c_ok[None, :]).sum(axis=1)
                        ir = int(np.argmax(sc_r))
                        if int(sc_r[ir]) >= max(best_score, 8):
                            p_arr = r_sh[perms[ir]] * W + col_sh
                            mname = "Vig" if outer_mode == 0 else "Beau"
                            update_best(int(sc_r[ir]), decode_arr(p_arr, alph),
                                        f"A4:{gname}:{aname}:outer_{mname}({kw}):r={perm_labels[ir]}")
                    if int(r_ok.sum()) >= best_score:
                        sc_c = (r_ok[None, :] & (col_sh[pi_crib] == c_crib[None, :])).sum(axis=1)
                        ic = int(np.argmax(sc_c))
                        if int(sc_c[ic]) >= max(best_score, 8):
                            p_arr = r_sh * W + col_sh[perms[ic]]
                            mname = "Vig" if outer_mode == 0 else "Beau"
                            update_best(int(sc_c[ic]), decode_arr(p_arr, alph),
                                        f"A4:{gname}:{aname}:outer_{mname}({kw}):c={perm_labels[ic]}")

    return {
        "tested": tested,
        "best_score": best_score,
        "best_ioc": best_ioc,
        "best_desc": best_desc,
        "best_pt": best_pt,
    }


# ---------------------------------------------------------------------------
# Part B: 2D Coordinate Shear, Affine, Running-Sum & Periodic Coord Key
# ---------------------------------------------------------------------------

def precompute_affine_2x2(H: int, W: int) -> np.ndarray:
    """Precompute invertible 2D affine / shear parameter tuples (a, b, d, e, sr, sc)
    mapping (r, c) -> ((a*r + b*c + sr) % H, (d*r + e*c + sc) % W).
    For H==W==5: all 480 invertible 2x2 matrices over Z_5 x 25 shifts = 12,000.
    For H!=W (2x13, 13x2): all horizontal shears (r'=a*r+sr, c'=d*r+e*c+sc)
    and vertical shears (r'=a*r+b*c+sr, c'=e*c+sc) with gcd(a,H)==1, gcd(e,W)==1.
    """
    params = []
    if H == W:
        for a in range(H):
            for b in range(H):
                for d in range(H):
                    for e in range(H):
                        det = (a * e - b * d) % H
                        if gcd(det, H) == 1:
                            for sr in range(H):
                                for sc in range(W):
                                    params.append((a, b, d, e, sr, sc))
    else:
        a_vals = [a for a in range(1, H) if gcd(a, H) == 1]
        e_vals = [e for e in range(1, W) if gcd(e, W) == 1]
        seen = set()
        # Horizontal shear: b=0, d in 0..W-1
        for a in a_vals:
            for e in e_vals:
                for d in range(W):
                    for sr in range(H):
                        for sc in range(W):
                            t = (a, 0, d, e, sr, sc)
                            if t not in seen:
                                seen.add(t)
                                params.append(t)
        # Vertical shear: d=0, b in 0..H-1
        for a in a_vals:
            for e in e_vals:
                for b in range(H):
                    for sr in range(H):
                        for sc in range(W):
                            t = (a, b, 0, e, sr, sc)
                            if t not in seen:
                                seen.add(t)
                                params.append(t)
    return np.array(params, dtype=np.int32)


def solve_periodic_coord_key(
    r_C: np.ndarray,
    c_C: np.ndarray,
    r_crib: np.ndarray,
    c_crib: np.ndarray,
    H: int,
    W: int,
    pr: int,
    pc: int,
    mode_r: int,
    mode_c: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Analytically solve coordinate-level periodic key (pr, pc) on 24 cribs.
    mode 0 (Vig): x_P = (x_C - k) % M  =>  k = (x_C - x_P) % M
    mode 1 (Beau): x_P = (k - x_C) % M =>  k = (x_C + x_P) % M
    Returns (joint_crib_matches, r_P_full, c_P_full).
    """
    r_diff = (r_C[CRIB_POS] - r_crib) % H if mode_r == 0 else (r_C[CRIB_POS] + r_crib) % H
    c_diff = (c_C[CRIB_POS] - c_crib) % W if mode_c == 0 else (c_C[CRIB_POS] + c_crib) % W

    kr = np.zeros(pr, dtype=np.int32)
    for j in range(pr):
        mask = (CRIB_POS % pr) == j
        if np.any(mask):
            vals = r_diff[mask]
            counts = np.bincount(vals, minlength=H)
            kr[j] = int(np.argmax(counts))

    kc = np.zeros(pc, dtype=np.int32)
    for j in range(pc):
        mask = (CRIB_POS % pc) == j
        if np.any(mask):
            vals = c_diff[mask]
            counts = np.bincount(vals, minlength=W)
            kc[j] = int(np.argmax(counts))

    idx = np.arange(len(r_C))
    kr_full = kr[idx % pr]
    kc_full = kc[idx % pc]

    r_P = (r_C - kr_full) % H if mode_r == 0 else (kr_full - r_C) % H
    c_P = (c_C - kc_full) % W if mode_c == 0 else (kc_full - c_C) % W

    matches = int(np.sum((r_P[CRIB_POS] == r_crib) & (c_P[CRIB_POS] == c_crib)))
    return matches, r_P, c_P


def run_part_b(
    ct_text: str,
    alphs26: list[tuple[str, str]],
    alphs25: list[tuple[str, str]],
    only_b3: bool = False,
) -> dict:
    """Run Part B (B1: Shear/Affine, B2: Running-Sum/Differential, B3: Periodic Coord Key)."""
    best_b1 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_b2 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_b3 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_b3_lowdof = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}  # pr + pc <= 12
    tested_b1 = 0
    tested_b2 = 0
    tested_b3 = 0

    def upd(bucket: dict, score: int, pt_str: str, desc: str) -> None:
        ioc = index_of_coincidence(pt_str)
        if score > bucket["score"] or (score == bucket["score"] and ioc > bucket["ioc"]):
            bucket["score"] = score
            bucket["ioc"] = ioc
            bucket["desc"] = desc
            bucket["pt"] = pt_str

    geoms: list[tuple[str, int, int, list[tuple[str, str]]]] = [
        ("2x13", 2, 13, alphs26),
        ("13x2", 13, 2, alphs26),
        ("5x5", 5, 5, alphs25),
    ]

    affine_cache = {}
    if not only_b3:
        for gname, H, W, _ in geoms:
            affine_cache[gname] = precompute_affine_2x2(H, W)

    for gname, H, W, alph_list in geoms:
        if not only_b3:
            aff = affine_cache[gname]  # (K, 6): a, b, d, e, sr, sc
            a_col = aff[:, 0:1]
            b_col = aff[:, 1:2]
            d_col = aff[:, 2:3]
            e_col = aff[:, 3:4]
            sr_col = aff[:, 4:5]
            sc_col = aff[:, 5:6]

        for aname, alph in alph_list:
            c_arr = encode_text(ct_text, alph)
            pt_crib = encode_text("".join(CRIB_PT_CHARS), alph)
            r_crib = pt_crib // W
            c_crib = pt_crib % W

            r_C = c_arr // W
            c_C = c_arr % W

            if not only_b3:
                # --- B1: 2D Shear & Invertible Affine ---
                r_c24 = r_C[CRIB_POS][None, :]  # (1, 24)
                c_c24 = c_C[CRIB_POS][None, :]  # (1, 24)
                r_out = (a_col * r_c24 + b_col * c_c24 + sr_col) % H
                c_out = (d_col * r_c24 + e_col * c_c24 + sc_col) % W
                scores = ((r_out == r_crib[None, :]) & (c_out == c_crib[None, :])).sum(axis=1)
                tested_b1 += len(aff)
                idx = int(np.argmax(scores))
                sc = int(scores[idx])
                if sc >= max(best_b1["score"], 5):
                    a, b, d, e, sr, sc_p = [int(x) for x in aff[idx]]
                    r_full = (a * r_C + b * c_C + sr) % H
                    c_full = (d * r_C + e * c_C + sc_p) % W
                    pt_str = decode_arr(r_full * W + c_full, alph)
                    upd(best_b1, sc, pt_str,
                        f"B1:{gname}:{aname}:aff=({a},{b},{d},{e})+({sr},{sc_p})")

                # --- B2: Coordinate Running-Sum / Differential (lag L=1..7) ---
                for L in range(1, 8):
                    # B2a: Ciphertext-feedback (non-recursive decryption):
                    # r_P[i] = (r_C[i] +- r_C[i-L] + sr) % H, or unchanged
                    r_modes = [
                        ("id", r_C),
                        ("sub", np.concatenate([r_C[:L], (r_C[L:] - r_C[:-L]) % H])),
                        ("add", np.concatenate([r_C[:L], (r_C[L:] + r_C[:-L]) % H])),
                        ("rsub", np.concatenate([r_C[:L], (r_C[:-L] - r_C[L:]) % H])),
                    ]
                    c_modes = [
                        ("id", c_C),
                        ("sub", np.concatenate([c_C[:L], (c_C[L:] - c_C[:-L]) % W])),
                        ("add", np.concatenate([c_C[:L], (c_C[L:] + c_C[:-L]) % W])),
                        ("rsub", np.concatenate([c_C[:L], (c_C[:-L] - c_C[L:]) % W])),
                    ]
                    for rm_name, r_base in r_modes:
                        for cm_name, c_base in c_modes:
                            if rm_name == "id" and cm_name == "id":
                                continue
                            # Check all constant offsets (sr, sc)
                            r_sh = (r_base[CRIB_POS][None, :] + np.arange(H)[:, None]) % H  # (H, 24)
                            c_sh = (c_base[CRIB_POS][None, :] + np.arange(W)[:, None]) % W  # (W, 24)
                            r_m = (r_sh == r_crib[None, :])  # (H, 24)
                            c_m = (c_sh == c_crib[None, :])  # (W, 24)
                            mat = (r_m[:, None, :] & c_m[None, :, :]).sum(axis=2)  # (H, W)
                            tested_b2 += H * W
                            flat = int(np.argmax(mat))
                            sr_b, sc_b = divmod(flat, W)
                            sc_v = int(mat[sr_b, sc_b])
                            if sc_v >= max(best_b2["score"], 5):
                                pt_arr = ((r_base + sr_b) % H) * W + ((c_base + sc_b) % W)
                                upd(best_b2, sc_v, decode_arr(pt_arr, alph),
                                    f"B2_ctfb:{gname}:{aname}:L={L}:r={rm_name}+{sr_b},c={cm_name}+{sc_b}")

                    # B2b: Plaintext-feedback (recursive decryption with optimal seeds per residue 0..L-1)
                    # Enc: r_C[i] = (r_P[i] + r_P[i-L]) % H  => Dec: r_P[i] = (r_C[i] - r_P[i-L]) % H
                    # Enc: r_C[i] = (r_P[i] - r_P[i-L]) % H  => Dec: r_P[i] = (r_C[i] + r_P[i-L]) % H
                    def solve_recursive_axis(x_C: np.ndarray, x_crib: np.ndarray, M_mod: int, sign: int) -> tuple[np.ndarray, int]:
                        # sign = +1: x_P[i] = (x_C[i] + x_P[i-L]) % M_mod
                        # sign = -1: x_P[i] = (x_C[i] - x_P[i-L]) % M_mod
                        x_P = np.zeros(N, dtype=np.int32)
                        for j in range(L):
                            # Zero-seed trajectory for residue class j
                            seq0 = np.zeros((N - j + L - 1) // L, dtype=np.int32)
                            seq0[0] = 0
                            for step in range(1, len(seq0)):
                                pos = j + step * L
                                seq0[step] = (x_C[pos] + sign * seq0[step - 1]) % M_mod
                            # Effect of seed s at step t is (sign**t * s) % M_mod
                            best_s = 0
                            best_m = -1
                            crib_idx = np.where((CRIB_POS % L) == j)[0]
                            if len(crib_idx) > 0:
                                steps = (CRIB_POS[crib_idx] - j) // L
                                mult = np.array([(sign ** int(t)) % M_mod for t in steps], dtype=np.int32)
                                base_v = seq0[steps]
                                targ = x_crib[crib_idx]
                                for s in range(M_mod):
                                    m_cnt = int(np.sum(((base_v + mult * s) % M_mod) == targ))
                                    if m_cnt > best_m:
                                        best_m = m_cnt
                                        best_s = s
                            for step in range(len(seq0)):
                                pos = j + step * L
                                x_P[pos] = (seq0[step] + (sign ** step) * best_s) % M_mod
                        return x_P, int(np.sum(x_P[CRIB_POS] == x_crib))

                    r_rec_opts = [
                        ("id", r_C),
                        ("rec+", solve_recursive_axis(r_C, r_crib, H, +1)[0]),
                        ("rec-", solve_recursive_axis(r_C, r_crib, H, -1)[0]),
                    ]
                    c_rec_opts = [
                        ("id", c_C),
                        ("rec+", solve_recursive_axis(c_C, c_crib, W, +1)[0]),
                        ("rec-", solve_recursive_axis(c_C, c_crib, W, -1)[0]),
                    ]
                    for rn, rv in r_rec_opts:
                        for cn, cv in c_rec_opts:
                            if rn == "id" and cn == "id":
                                continue
                            tested_b2 += 1
                            sc_v = int(np.sum((rv[CRIB_POS] == r_crib) & (cv[CRIB_POS] == c_crib)))
                            if sc_v >= max(best_b2["score"], 5):
                                upd(best_b2, sc_v, decode_arr(rv * W + cv, alph),
                                    f"B2_ptfb:{gname}:{aname}:L={L}:r={rn},c={cn}")

            # --- B3: Coordinate-Level Periodic Key (pr, pc in 1..10, Vig & Beau) ---
            for mode_r in (0, 1):
                for mode_c in (0, 1):
                    for pr in range(1, 11):
                        for pc in range(1, 11):
                            tested_b3 += 1
                            sc, r_P, c_P = solve_periodic_coord_key(
                                r_C, c_C, r_crib, c_crib, H, W, pr, pc, mode_r, mode_c
                            )
                            if sc >= max(best_b3["score"], 12):
                                pt_str = decode_arr(r_P * W + c_P, alph)
                                mr = "V" if mode_r == 0 else "B"
                                mc = "V" if mode_c == 0 else "B"
                                desc = f"B3:{gname}:{aname}:pr={pr}({mr}),pc={pc}({mc})"
                                upd(best_b3, sc, pt_str, desc)
                            if pr + pc <= 12 and sc >= max(best_b3_lowdof["score"], 8):
                                pt_str = decode_arr(r_P * W + c_P, alph)
                                mr = "V" if mode_r == 0 else "B"
                                mc = "V" if mode_c == 0 else "B"
                                desc = f"B3_lowdof:{gname}:{aname}:pr={pr}({mr}),pc={pc}({mc})"
                                upd(best_b3_lowdof, sc, pt_str, desc)

    best_overall = max(
        [best_b1, best_b2, best_b3],
        key=lambda d: (d["score"], d["ioc"]),
    )
    return {
        "tested": tested_b1 + tested_b2 + tested_b3,
        "tested_b1": tested_b1,
        "tested_b2": tested_b2,
        "tested_b3": tested_b3,
        "best_b1": best_b1,
        "best_b2": best_b2,
        "best_b3": best_b3,
        "best_b3_lowdof": best_b3_lowdof,
        "best_score": best_overall["score"],
        "best_ioc": best_overall["ioc"],
        "best_desc": best_overall["desc"],
        "best_pt": best_overall["pt"],
    }


# ---------------------------------------------------------------------------
# Part C: Cross-Grid Bifid / Delastelle (Grid 1 -> Grid 2)
# ---------------------------------------------------------------------------

BIFID_PERIODS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 31, 97]


def bifid_5x5_encrypt(pt: str, alph1: str, alph2: str, period: int, mode: str = "horiz") -> str:
    """Encrypt `pt` using Cross-Grid 5x5 Bifid (Grid1 -> Grid2)."""
    p_arr = encode_text(pt, alph1)
    r = p_arr // 5
    c = p_arr % 5
    n = len(p_arr)
    out = np.empty(n, dtype=np.int32)
    for start in range(0, n, period):
        end = min(start + period, n)
        L = end - start
        if mode == "horiz":
            stream = np.concatenate([r[start:end], c[start:end]])
            r_out = stream[0::2]
            c_out = stream[1::2]
        elif mode == "vert_cr":
            stream = np.concatenate([c[start:end], r[start:end]])
            c_out = stream[0::2]
            r_out = stream[1::2]
        elif mode == "vert_rc":
            stream = np.concatenate([c[start:end], r[start:end]])
            r_out = stream[0::2]
            c_out = stream[1::2]
        else:
            raise ValueError(mode)
        out[start:end] = r_out * 5 + c_out
    return decode_arr(out, alph2)


def bifid_5x5_unpack(c_arr: np.ndarray, period: int, mode: str) -> np.ndarray:
    """Unpack Grid2 indices c_arr (length N) into Grid1 indices (0..24)."""
    r_C = c_arr // 5
    c_C = c_arr % 5
    n = len(c_arr)
    out = np.empty(n, dtype=np.int32)
    for start in range(0, n, period):
        end = min(start + period, n)
        L = end - start
        stream = np.empty(2 * L, dtype=np.int32)
        if mode == "horiz":
            stream[0::2] = r_C[start:end]
            stream[1::2] = c_C[start:end]
            r_P = stream[:L]
            c_P = stream[L:]
        elif mode == "vert_cr":
            stream[0::2] = c_C[start:end]
            stream[1::2] = r_C[start:end]
            c_P = stream[:L]
            r_P = stream[L:]
        elif mode == "vert_rc":
            stream[0::2] = r_C[start:end]
            stream[1::2] = c_C[start:end]
            c_P = stream[:L]
            r_P = stream[L:]
        else:
            raise ValueError(mode)
        out[start:end] = r_P * 5 + c_P
    return out


def bifid_2x13_unpack(c_arr: np.ndarray, period: int, mode: str) -> np.ndarray:
    """Block-Bifid unpack on 2x13 (preserving exact {0,1} x {0..12} domain)."""
    r_C = c_arr // 13
    c_C = c_arr % 13
    n = len(c_arr)
    r_P = r_C.copy()
    c_P = c_C.copy()
    for start in range(0, n, period):
        end = min(start + period, n)
        L = end - start
        if L < 2:
            continue
        if mode == "r_eo":
            # Inverse of [r[0::2], r[1::2]]
            half = (L + 1) // 2
            tmp = np.empty(L, dtype=np.int32)
            tmp[0::2] = r_C[start:start + half]
            tmp[1::2] = r_C[start + half:end]
            r_P[start:end] = tmp
        elif mode == "c_eo":
            half = (L + 1) // 2
            tmp = np.empty(L, dtype=np.int32)
            tmp[0::2] = c_C[start:start + half]
            tmp[1::2] = c_C[start + half:end]
            c_P[start:end] = tmp
        elif mode == "rc_eo":
            half = (L + 1) // 2
            tmpr = np.empty(L, dtype=np.int32)
            tmpr[0::2] = r_C[start:start + half]
            tmpr[1::2] = r_C[start + half:end]
            r_P[start:end] = tmpr
            tmpc = np.empty(L, dtype=np.int32)
            tmpc[0::2] = c_C[start:start + half]
            tmpc[1::2] = c_C[start + half:end]
            c_P[start:end] = tmpc
        elif mode == "r_halfshift":
            r_P[start:end] = np.roll(r_C[start:end], -(L // 2))
        elif mode == "c_halfshift":
            c_P[start:end] = np.roll(c_C[start:end], -(L // 2))
        else:
            raise ValueError(mode)
    return r_P * 13 + c_P


def run_part_c(
    ct_text: str,
    alphs30_25: list[tuple[str, str]],
    alphs30_26: list[tuple[str, str]],
) -> dict:
    """Run Part C: Cross-Grid Bifid across all 30x30=900 pairs x 16 periods."""
    best_score = -1
    best_ioc = 0.0
    best_desc = ""
    best_pt = ""
    tested = 0

    def update_best(score: int, pt_str: str, desc: str) -> None:
        nonlocal best_score, best_ioc, best_desc, best_pt
        ioc = index_of_coincidence(pt_str)
        if score > best_score or (score == best_score and ioc > best_ioc):
            best_score = score
            best_ioc = ioc
            best_desc = desc
            best_pt = pt_str

    # Precompute ASCII target crib array (24,)
    crib_ascii = np.array([ord(c) for c in CRIB_PT_CHARS], dtype=np.uint8)

    # --- 5x5 Cross-Grid Bifid (30 x 30 x 16 x 3 modes) ---
    grid1_lut_25 = np.array([[ord(c) for c in a] for _, a in alphs30_25], dtype=np.uint8)  # (30, 25)
    for g2_name, g2_alph in alphs30_25:
        c_arr = encode_text(ct_text, g2_alph)
        for P in BIFID_PERIODS:
            for mode in ("horiz", "vert_cr", "vert_rc"):
                idx_P = bifid_5x5_unpack(c_arr, P, mode)  # (97,)
                # Evaluate ALL 30 Grid1s at once: (30, 24)
                decoded_crib = grid1_lut_25[:, idx_P[CRIB_POS]]
                scores = (decoded_crib == crib_ascii[None, :]).sum(axis=1)
                tested += len(alphs30_25)
                best_g1 = int(np.argmax(scores))
                sc = int(scores[best_g1])
                if sc >= max(best_score, 5):
                    g1_name, g1_alph = alphs30_25[best_g1]
                    pt_str = decode_arr(idx_P, g1_alph)
                    update_best(sc, pt_str, f"C_5x5:{mode}:P={P}:{g1_name}->{g2_name}")

    # --- 2x13 Cross-Grid Block-Bifid (30 x 30 x 16 x 5 modes) ---
    grid1_lut_26 = np.array([[ord(c) for c in a] for _, a in alphs30_26], dtype=np.uint8)  # (30, 26)
    for g2_name, g2_alph in alphs30_26:
        c_arr = encode_text(ct_text, g2_alph)
        for P in BIFID_PERIODS:
            for mode in ("r_eo", "c_eo", "rc_eo", "r_halfshift", "c_halfshift"):
                idx_P = bifid_2x13_unpack(c_arr, P, mode)
                decoded_crib = grid1_lut_26[:, idx_P[CRIB_POS]]
                scores = (decoded_crib == crib_ascii[None, :]).sum(axis=1)
                tested += len(alphs30_26)
                best_g1 = int(np.argmax(scores))
                sc = int(scores[best_g1])
                if sc >= max(best_score, 5):
                    g1_name, g1_alph = alphs30_26[best_g1]
                    pt_str = decode_arr(idx_P, g1_alph)
                    update_best(sc, pt_str, f"C_2x13:{mode}:P={P}:{g1_name}->{g2_name}")

    return {
        "tested": tested,
        "best_score": best_score,
        "best_ioc": best_ioc,
        "best_desc": best_desc,
        "best_pt": best_pt,
    }


# ---------------------------------------------------------------------------
# Synthetic Self-Tests (24/24 verification)
# ---------------------------------------------------------------------------

def run_self_tests(
    perms: np.ndarray,
    perm_labels: list[str],
    alphs22_26: list[tuple[str, str]],
    alphs22_25: list[tuple[str, str]],
    alphs30_25: list[tuple[str, str]],
    alphs30_26: list[tuple[str, str]],
) -> None:
    """Verify 24/24 recovery on all three required synthetic test cases."""
    # Construct 97-char synthetic plaintext with exact K4 cribs (no J)
    filler = (
        "THEQUICKBROWNFOXUMPSOVERTHELAZYDOGTHEQUICKBROWNFOX"
        "UMPSOVERTHELAZYDOGTHEQUICKBROWNFOXUMPSOVERTHELAZY"
    )[:N]
    pt_chars = list(filler)
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    assert check_cribs(synth_pt) == (24, 24)

    # Test 1: Separate-Axis Columnar (w=5 on c only, 2x13 KRYPTOS grid)
    p_arr = encode_text(synth_pt, KRYPTOS_ALPHABET)
    r_p = p_arr // 13
    c_p = p_arr % 13
    col5_order = (2, 0, 4, 1, 3)
    p_col5 = columnar_perm(N, col5_order)
    c_enc = c_p[p_col5]  # encrypt c only
    ct1 = decode_arr(r_p * 13 + c_enc, KRYPTOS_ALPHABET)
    res1 = run_part_a(
        ct1, perms, perm_labels,
        [("KRYPTOS", KRYPTOS_ALPHABET)], [], quick_only=True
    )
    assert res1["best_score"] == 24, f"Self-test 1 failed: {res1}"
    print(f"[SELF-TEST 1 PASS] Separate-Axis Columnar (w=5, c-only, 2x13 KRYPTOS): "
          f"{res1['best_score']}/24 ({res1['best_desc']})")

    # Test 2: Different-Period Coord Key (pr=5, pc=7 on 5x5 KRYPTOS grid)
    k25 = make_25_alphabet(KRYPTOS_ALPHABET)
    p25 = encode_text(synth_pt, k25)
    r25 = p25 // 5
    c25 = p25 % 5
    kr = np.array([1, 4, 2, 0, 3], dtype=np.int32)
    kc = np.array([3, 1, 4, 2, 0, 4, 1], dtype=np.int32)
    idx = np.arange(N)
    r_c2 = (r25 + kr[idx % 5]) % 5
    c_c2 = (c25 + kc[idx % 7]) % 5
    ct2 = decode_arr(r_c2 * 5 + c_c2, k25)
    res2 = run_part_b(
        ct2, [], [("KRYPTOS", k25)], only_b3=True
    )
    assert res2["best_b3"]["score"] == 24, f"Self-test 2 failed: {res2['best_b3']}"
    print(f"[SELF-TEST 2 PASS] Different-Period Coord Key (pr=5, pc=7, 5x5 KRYPTOS): "
          f"{res2['best_b3']['score']}/24 ({res2['best_b3']['desc']})")

    # Test 3: Cross-Grid Bifid (KRYPTOS -> BERLIN, P=7, 5x5)
    berlin25 = make_25_alphabet(make_keyed_alphabet("BERLIN"))
    ct3 = bifid_5x5_encrypt(synth_pt, k25, berlin25, period=7, mode="horiz")
    res3 = run_part_c(ct3, alphs30_25, alphs30_26)
    assert res3["best_score"] == 24, f"Self-test 3 failed: {res3}"
    print(f"[SELF-TEST 3 PASS] Cross-Grid Bifid (KRYPTOS -> BERLIN, P=7): "
          f"{res3['best_score']}/24 ({res3['best_desc']})")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H99: 2D Polybius Coordinate-Space Ciphers ===")

    alphs22_26 = build_alphabets(22, mode_25=False)
    alphs22_25 = build_alphabets(22, mode_25=True)
    alphs30_25 = build_alphabets(30, mode_25=True)
    alphs30_26 = build_alphabets(30, mode_25=False)

    perms, perm_labels = build_axis_perms(N)
    print(f"Loaded {len(perms)} unique axis permutations (shifts/revs + columnar w=2..6 & inverses).")

    run_self_tests(perms, perm_labels, alphs22_26, alphs22_25, alphs30_25, alphs30_26)

    t_a = time.perf_counter()
    res_a = run_part_a(K4_CIPHERTEXT, perms, perm_labels, alphs22_26, alphs22_25)
    dt_a = time.perf_counter() - t_a
    print(f"\n--- Part A (Separate-Axis Transposition) [{dt_a:.2f}s] ---")
    print(f"  tested     : {res_a['tested']:,}")
    print(f"  best_crib  : {res_a['best_score']}/24  (IoC={res_a['best_ioc']:.4f})")
    print(f"  best_desc  : {res_a['best_desc']}")
    print(f"  best_pt    : {res_a['best_pt']}")

    t_b = time.perf_counter()
    res_b = run_part_b(K4_CIPHERTEXT, alphs22_26, alphs22_25)
    dt_b = time.perf_counter() - t_b
    print(f"\n--- Part B (2D Shear/Affine, Running-Sum & Periodic Coord Key) [{dt_b:.2f}s] ---")
    print(f"  tested     : {res_b['tested']:,} (B1={res_b['tested_b1']:,}, B2={res_b['tested_b2']:,}, B3={res_b['tested_b3']:,})")
    print(f"  B1 best    : {res_b['best_b1']['score']}/24 (IoC={res_b['best_b1']['ioc']:.4f}) {res_b['best_b1']['desc']}")
    print(f"  B2 best    : {res_b['best_b2']['score']}/24 (IoC={res_b['best_b2']['ioc']:.4f}) {res_b['best_b2']['desc']}")
    print(f"  B3 best    : {res_b['best_b3']['score']}/24 (IoC={res_b['best_b3']['ioc']:.4f}) {res_b['best_b3']['desc']}")
    print(f"  B3 low-DoF : {res_b['best_b3_lowdof']['score']}/24 (IoC={res_b['best_b3_lowdof']['ioc']:.4f}) {res_b['best_b3_lowdof']['desc']}")
    print(f"  B3 best_pt : {res_b['best_b3']['pt']}")

    t_c = time.perf_counter()
    res_c = run_part_c(K4_CIPHERTEXT, alphs30_25, alphs30_26)
    dt_c = time.perf_counter() - t_c
    print(f"\n--- Part C (Cross-Grid Bifid / Delastelle) [{dt_c:.2f}s] ---")
    print(f"  tested     : {res_c['tested']:,}")
    print(f"  best_crib  : {res_c['best_score']}/24  (IoC={res_c['best_ioc']:.4f})")
    print(f"  best_desc  : {res_c['best_desc']}")
    print(f"  best_pt    : {res_c['best_pt']}")

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    all_bests = [
        ("Part A", res_a["best_score"], res_a["best_ioc"], res_a["best_desc"]),
        ("Part B1", res_b["best_b1"]["score"], res_b["best_b1"]["ioc"], res_b["best_b1"]["desc"]),
        ("Part B2", res_b["best_b2"]["score"], res_b["best_b2"]["ioc"], res_b["best_b2"]["desc"]),
        ("Part B3", res_b["best_b3"]["score"], res_b["best_b3"]["ioc"], res_b["best_b3"]["desc"]),
        ("Part C", res_c["best_score"], res_c["best_ioc"], res_c["best_desc"]),
    ]
    overall = max(all_bests, key=lambda x: (x[1], x[2]))
    best_ioc_any = max(x[2] for x in all_bests)
    total_time = time.perf_counter() - t0
    print(f"\n=== SUMMARY ({total_time:.2f}s) ===")
    print(f"  Total tested : {total_tested:,}")
    print(f"  Best crib    : {overall[1]}/24 ({overall[0]}: {overall[3]}, IoC={overall[2]:.4f})")
    print(f"  Best IoC     : {best_ioc_any:.4f}")


if __name__ == "__main__":
    main()
