"""Experiment H26: Two-Stage Hybrid — Arbitrary Monoalphabetic / Homophonic /
General Periodic Bijection (Quagmire I-IV) x Columnar & Matrix Transposition.

Tests two major 2-stage spaces not covered by H03 (which only tested Vigenere/
Beaufort/Variant shifts after transposition):

  Part A1 — Arbitrary Monoalphabetic Substitution (ALL 26! permutations) x Transposition:
    - Mathematical proof + numerical verification that IoC(C) == IoC(P) for any
      bijection in S_26 and any transposition in S_97 (in either order).
    - Monte Carlo comparison of 97-char English IoC vs K4's IoC = 0.036082.
    - Exhaustive p=1 bijection conflict check across all transpositions.

  Part A2 — Homophonic Substitution (1-to-2/3 mapping of E, T, A, O, N) + Transposition:
    - Monte Carlo IoC analysis showing whether homophonic splitting can explain
      K4's IoC = 0.036082 on a 26-letter alphabet.
    - Exhaustive CT->PT functional consistency (0 conflicts on the 24 cribs) and
      26-letter alphabet-budget check across all transpositions.

  Part B — General Periodic Bijection (Quagmire I-IV / ANY p arbitrary 26-letter
           substitution alphabets, covering all (26!)^p tables simultaneously!)
           x Columnar Transposition (w=2..7 all 5,912 perms x fwd/inv, pad-end
           & pad-start) + K3 Matrix Rotations (98/99/100 single & double):
    - Vectorized periodic IoC scan for p = 2..12 (threshold >= 0.060 and >= 0.055).
    - Exact 0-bijection-conflict check on the 24 crib positions for p = 1..12
      (both Sub->Trans and Trans->Sub orders).
    - Joint filter: (T, p) passing BOTH 0 bijection conflicts AND periodic IoC >= 0.060.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    STD_ALPHABET,
    index_of_coincidence,
    periodic_ioc,
)
from k4.k123 import decrypt_k1, decrypt_k2

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)

ALPHA_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
CT_INT = np.array([ALPHA_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.uint8)
PT_CRIB_INT = np.array(
    [ALPHA_IDX[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.uint8
)
P_EQ_ALL = PT_CRIB_INT[:, None] == PT_CRIB_INT[None, :]  # (24, 24) bool

PERIODS_BIJ = tuple(range(1, 13))   # p = 1..12
PERIODS_IOC = tuple(range(2, 13))   # p = 2..12
ALPHABET_VALS = np.arange(26, dtype=np.uint8)

# Precompute residue groupings for Sub -> Trans (coset = crib_pos % p)
SUB_TRANS_GROUPS: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
for _p in PERIODS_BIJ:
    _groups: list[tuple[np.ndarray, np.ndarray]] = []
    for _r in range(_p):
        _idxs = np.where((CRIB_POS % _p) == _r)[0]
        if len(_idxs) >= 2:
            _peq = PT_CRIB_INT[_idxs, None] == PT_CRIB_INT[None, _idxs]
            _groups.append((_idxs, _peq))
    SUB_TRANS_GROUPS[_p] = _groups

# Precompute coset index slices for periodic_ioc(M, p)
COSET_SLICES: dict[int, list[tuple[np.ndarray, int]]] = {}
for _p in PERIODS_IOC:
    _slices: list[tuple[np.ndarray, int]] = []
    for _r in range(_p):
        _idx = np.arange(_r, N, _p, dtype=np.int32)
        _L = len(_idx)
        if _L >= 2:
            _slices.append((_idx, _L * (_L - 1)))
    COSET_SLICES[_p] = _slices


# =============================================================================
# Permutation / Transposition Generators (matching H03 conventions)
# =============================================================================

def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def columnar_pi(
    width: int,
    col_order: tuple[int, ...],
    length: int = N,
    pad_start: bool = False,
) -> list[int]:
    if not pad_start:
        q, r = divmod(length, width)
        pi: list[int] = []
        for col in col_order:
            col_len = q + (1 if col < r else 0)
            for row in range(col_len):
                pi.append(row * width + col)
        return pi

    pad = (width - (length % width)) % width
    total = length + pad
    rows = total // width
    pi = []
    for col in col_order:
        for row in range(rows):
            cell = row * width + col - pad
            if 0 <= cell < length:
                pi.append(cell)
    return pi


def _spiral_coords(h: int, w: int, clockwise: bool = True) -> list[tuple[int, int]]:
    top, bottom, left, right = 0, h - 1, 0, w - 1
    coords: list[tuple[int, int]] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                coords.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                coords.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, left))
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                coords.append((r, left))
            left += 1
            for c in range(left, right + 1):
                coords.append((bottom, c))
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, right))
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((top, c))
                top += 1
    return coords


def grid_routes(h: int, w: int) -> dict[str, list[tuple[int, int]]]:
    routes: dict[str, list[tuple[int, int]]] = {}
    routes["rot90_cw"] = [(r, c) for c in range(w) for r in range(h - 1, -1, -1)]
    routes["rot90_ccw"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h)]
    routes["rot180"] = [(r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1)]
    routes["col_tb_lr"] = [(r, c) for c in range(w) for r in range(h)]
    routes["col_bt_rl"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1)]
    routes["snake_row_lr"] = [
        (r, c)
        for r in range(h)
        for c in (range(w) if r % 2 == 0 else range(w - 1, -1, -1))
    ]
    routes["snake_row_rl"] = [
        (r, c)
        for r in range(h)
        for c in (range(w - 1, -1, -1) if r % 2 == 0 else range(w))
    ]
    routes["snake_col_tb"] = [
        (r, c)
        for c in range(w)
        for r in (range(h) if c % 2 == 0 else range(h - 1, -1, -1))
    ]
    routes["snake_col_bt"] = [
        (r, c)
        for c in range(w)
        for r in (range(h - 1, -1, -1) if c % 2 == 0 else range(h))
    ]
    sp_cw = _spiral_coords(h, w, clockwise=True)
    sp_ccw = _spiral_coords(h, w, clockwise=False)
    routes["spiral_cw_in"] = sp_cw
    routes["spiral_ccw_in"] = sp_ccw
    routes["spiral_cw_out"] = list(reversed(sp_cw))
    routes["spiral_ccw_out"] = list(reversed(sp_ccw))
    diag1: list[tuple[int, int]] = []
    diag_zz: list[tuple[int, int]] = []
    for s in range(h + w - 1):
        d = [(r, s - r) for r in range(max(0, s - w + 1), min(h, s + 1))]
        diag1.extend(d)
        diag_zz.extend(d if s % 2 == 0 else reversed(d))
    routes["diag_tl_br"] = diag1
    routes["diag_zigzag"] = diag_zz
    diag2: list[tuple[int, int]] = []
    for diff in range(-(w - 1), h):
        for r in range(h):
            c = r - diff
            if 0 <= c < w:
                diag2.append((r, c))
    routes["diag_anti"] = diag2
    return routes


def route_pi(
    h: int,
    w: int,
    coords: list[tuple[int, int]],
    pad_pos: str = "end",
    length: int = N,
) -> list[int]:
    total = h * w
    pad = total - length
    cells = (
        list(range(length)) + [-1] * pad
        if pad_pos == "end"
        else [-1] * pad + list(range(length))
    )
    pi: list[int] = []
    for r, c in coords:
        val = cells[r * w + c]
        if val != -1:
            pi.append(val)
    return pi


def compose_pi(pi2: list[int], pi1: list[int]) -> list[int]:
    return [pi1[j] for j in pi2]


def build_all_transpositions() -> tuple[list[str], np.ndarray, dict[str, int]]:
    """Build unique transpositions: identity + columnar w=2..7 (pad-end & pad-start, fwd/inv) + K3 98/99/100."""
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    counts: dict[str, int] = {}

    def add_unique(desc: str, sigma: list[int]) -> bool:
        t = tuple(sigma)
        if t in seen:
            return False
        seen.add(t)
        descs.append(desc)
        sigmas.append(sigma)
        return True

    # 0. Identity
    add_unique("identity", list(range(N)))
    counts["identity"] = 1

    # 1. Columnar w=2..7 (incomplete / pad-end): 5,912 perms x 2 (fwd/inv) = 11,824 raw
    col_end_raw = 0
    col_end_uniq = 0
    for w in range(2, 8):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm, pad_start=False)
            sigma = invert_perm(pi)
            col_end_raw += 2
            if add_unique(f"col_w{w}_fwd_{perm}", sigma):
                col_end_uniq += 1
            if add_unique(f"col_w{w}_inv_{perm}", pi):
                col_end_uniq += 1
    counts["columnar_w2_7_padend_raw"] = col_end_raw
    counts["columnar_w2_7_padend_uniq"] = col_end_uniq

    # 2. Columnar w=2..7 (complete / pad-start): 5,912 perms x 2 = 11,824 raw
    col_start_raw = 0
    col_start_uniq = 0
    for w in range(2, 8):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm, pad_start=True)
            sigma = invert_perm(pi)
            col_start_raw += 2
            if add_unique(f"col_padstart_w{w}_fwd_{perm}", sigma):
                col_start_uniq += 1
            if add_unique(f"col_padstart_w{w}_inv_{perm}", pi):
                col_start_uniq += 1
    counts["columnar_w2_7_padstart_raw"] = col_start_raw
    counts["columnar_w2_7_padstart_uniq"] = col_start_uniq

    # 3. K3-style matrix / route rotations for padded sizes 98, 99, 100 (single + double)
    shapes_by_size: dict[int, list[tuple[int, int]]] = {
        98: [(7, 14), (14, 7)],
        99: [(9, 11), (11, 9)],
        100: [(10, 10), (5, 20), (20, 5), (4, 25), (25, 4)],
    }
    rm_uniq = 0

    def add_rm(desc: str, pi: list[int]) -> None:
        nonlocal rm_uniq
        sigma = invert_perm(pi)
        if add_unique(f"{desc}_fwd", sigma):
            rm_uniq += 1
        if add_unique(f"{desc}_inv", pi):
            rm_uniq += 1

    single_rot_pis: dict[int, list[tuple[str, list[int]]]] = {98: [], 99: [], 100: []}
    for size, shapes in shapes_by_size.items():
        for h, w in shapes:
            routes = grid_routes(h, w)
            for pad_pos in ("end", "start"):
                for rname, coords in routes.items():
                    pi = route_pi(h, w, coords, pad_pos=pad_pos)
                    add_rm(f"grid_{h}x{w}_{rname}_pad{pad_pos}", pi)
                    if rname in ("rot90_cw", "rot90_ccw", "col_tb_lr", "spiral_cw_in"):
                        single_rot_pis[size].append((f"{h}x{w}_{rname}_{pad_pos}", pi))

    for size, rot_list in single_rot_pis.items():
        for name1, pi1 in rot_list:
            for name2, pi2 in rot_list:
                comp = compose_pi(pi2, pi1)
                add_rm(f"double{size}_{name1}_then_{name2}", comp)

    counts["k3_matrix_rotations_98_99_100_uniq"] = rm_uniq
    counts["total_unique_T"] = len(sigmas)
    return descs, np.array(sigmas, dtype=np.int32), counts


# =============================================================================
# Vectorized Periodic IoC & Bijection / Homophonic Checks
# =============================================================================

def batch_periodic_ioc(m_int: np.ndarray, period: int) -> np.ndarray:
    """Compute exact periodic_ioc(M, period) for a batch (B, 97) of uint8 in 0..25."""
    slices = COSET_SLICES[period]
    B = m_int.shape[0]
    acc = np.zeros(B, dtype=np.float64)
    for idx, denom in slices:
        sub = m_int[:, idx]  # (B, L_r)
        counts = (sub[:, :, None] == ALPHABET_VALS[None, None, :]).sum(axis=1)  # (B, 26)
        num = (counts * (counts - 1)).sum(axis=1)
        acc += num / denom
    return acc / len(slices)


def batch_sub_trans_bijection_conflicts(m_crib: np.ndarray, period: int) -> np.ndarray:
    """Count bijection conflict pairs on the 24 cribs for Sub->Trans at `period`.

    A pair (a, b) in the same residue class conflicts iff (P[a]==P[b]) != (M[a]==M[b]).
    0 conflicts <=> there exists a valid periodic bijection matching 24/24 cribs.
    """
    B = m_crib.shape[0]
    conflicts = np.zeros(B, dtype=np.int16)
    for idxs, peq in SUB_TRANS_GROUPS[period]:
        sub = m_crib[:, idxs]  # (B, k)
        ceq = sub[:, :, None] == sub[:, None, :]  # (B, k, k)
        conflicts += ((ceq != peq[None, :, :]).sum(axis=(1, 2)) // 2).astype(np.int16)
    return conflicts


def batch_trans_sub_bijection_conflicts(
    m_crib: np.ndarray, sigmas_crib: np.ndarray, period: int
) -> np.ndarray:
    """Count bijection conflict pairs on the 24 cribs for Trans->Sub at `period`.

    In Trans->Sub, coset of crib position i is sigma[i] % period.
    Two crib positions (a, b) with same residue conflict iff (P[a]==P[b]) != (C[sigma[a]]==C[sigma[b]]).
    """
    R = (sigmas_crib % period).astype(np.uint8)  # (B, 24)
    same_res = R[:, :, None] == R[:, None, :]    # (B, 24, 24)
    c_eq = m_crib[:, :, None] == m_crib[:, None, :]
    diff = (c_eq != P_EQ_ALL[None, :, :]) & same_res
    return (diff.sum(axis=(1, 2)) // 2).astype(np.int16)


def batch_homophonic_ct_to_pt_conflicts(m_crib: np.ndarray) -> np.ndarray:
    """Count CT->PT conflict pairs on the 24 cribs for decodable homophonic substitution.

    In a decodable homophonic substitution, each CT symbol maps to a UNIQUE PT letter:
    C[sigma[a]] == C[sigma[b]] => P[a] == P[b].
    So a conflict occurs iff (C[sigma[a]] == C[sigma[b]]) AND (P[a] != P[b]).
    """
    c_eq = m_crib[:, :, None] == m_crib[:, None, :]
    diff = c_eq & (~P_EQ_ALL[None, :, :])
    return (diff.sum(axis=(1, 2)) // 2).astype(np.int16)


def homophonic_max_consistent_cribs(c_vals: np.ndarray) -> int:
    """Exact max number of cribs (out of 24) consistent with a CT->PT function.

    For each CT letter appearing in the 24 crib positions, pick its most frequent
    associated PT letter and sum those counts.
    """
    by_ct: dict[int, Counter[int]] = {}
    for p_val, c_val in zip(PT_CRIB_INT.tolist(), c_vals.tolist()):
        by_ct.setdefault(c_val, Counter())[p_val] += 1
    return sum(cnt.most_common(1)[0][1] for cnt in by_ct.values())


# =============================================================================
# Part A: Monoalphabetic & Homophonic Analysis
# =============================================================================

def run_part_a(descs: list[str], sigmas_arr: np.ndarray) -> dict:
    print("=" * 78)
    print("PART A: Arbitrary Monoalphabetic (26!) & Homophonic x Transposition")
    print("=" * 78)

    k4_ioc = index_of_coincidence(K4_CIPHERTEXT)
    k4_distinct = len(set(K4_CIPHERTEXT))
    crib_str = "".join(CRIB_CHARS[i] for i in sorted(CRIB_CHARS))
    crib_ioc = index_of_coincidence(crib_str)
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k1_ioc = index_of_coincidence(k1_pt)
    k2_ioc = index_of_coincidence(k2_pt)

    print(f"K4 length={N}, distinct letters={k4_distinct}/26, IoC={k4_ioc:.6f}")
    print(f"K4 cribs (24 chars, {len(set(crib_str))} distinct PT letters): IoC={crib_ioc:.6f}")
    print(f"K1 plaintext ({len(k1_pt)} chars): IoC={k1_ioc:.6f}")
    print(f"K2 plaintext ({len(k2_pt)} chars): IoC={k2_ioc:.6f}")

    # 1. Numerical verification of IoC invariance under arbitrary S_26 x S_97
    rng = np.random.default_rng(2026)
    probs = np.array([ENGLISH_FREQ[ch] / 100.0 for ch in STD_ALPHABET], dtype=np.float64)
    probs /= probs.sum()

    sample_pt = rng.choice(26, size=N, p=probs)
    base_counts = np.bincount(sample_pt, minlength=26)
    base_ioc = float((base_counts * (base_counts - 1)).sum()) / (N * (N - 1))
    max_diff = 0.0
    for _ in range(100):
        sub_perm = rng.permutation(26)
        trans_perm = rng.permutation(N)
        # Sub -> Trans
        c1 = sub_perm[sample_pt][trans_perm]
        cnt1 = np.bincount(c1, minlength=26)
        ioc1 = float((cnt1 * (cnt1 - 1)).sum()) / (N * (N - 1))
        # Trans -> Sub
        c2 = sub_perm[sample_pt[trans_perm]]
        cnt2 = np.bincount(c2, minlength=26)
        ioc2 = float((cnt2 * (cnt2 - 1)).sum()) / (N * (N - 1))
        max_diff = max(max_diff, abs(ioc1 - base_ioc), abs(ioc2 - base_ioc))
    assert max_diff < 1e-15, f"IoC invariance check failed: max_diff={max_diff}"
    print(f"[Proof Verification] 100 random (S_26 x S_97) trials (both orders): max |Delta IoC| = {max_diff:.1e}")

    # 2. Monte Carlo distribution of IoC for 97-char English plaintext
    n_mc = 20_000
    eng_samples = rng.choice(26, size=(n_mc, N), p=probs).astype(np.uint8)
    eng_counts = (eng_samples[:, :, None] == ALPHABET_VALS[None, None, :]).sum(axis=1)
    eng_iocs = (eng_counts * (eng_counts - 1)).sum(axis=1) / (N * (N - 1))
    eng_mean = float(eng_iocs.mean())
    eng_std = float(eng_iocs.std())
    eng_z = (k4_ioc - eng_mean) / eng_std
    eng_pval = float((eng_iocs <= k4_ioc).mean())
    print(
        f"[English 97-char MC, n={n_mc:,}] IoC mean={eng_mean:.5f}, std={eng_std:.5f}, "
        f"min={eng_iocs.min():.5f} | K4 z={eng_z:.2f}, P(IoC <= K4)={eng_pval:.6f}"
    )

    # 3. Homophonic substitution IoC simulation (1-to-2/3 mapping of frequent letters)
    # Scenario H1: Split E->3, T->2, A->2, O->2, N->2 (+6 symbols; drop 6 rarest J,Q,X,Z,V,K)
    # Scenario H2: Split E->3, T->3, A->2, O->2, I->2, N->2, S->2, R->2 (+10 symbols; drop 10 rarest)
    def simulate_homophonic_ioc(split_map: dict[str, int], label: str) -> tuple[float, float, float]:
        # Build effective symbol probabilities over 26 symbols by dropping rarest letters
        extra = sum(v - 1 for v in split_map.values())
        sorted_by_freq = sorted(STD_ALPHABET, key=lambda ch: ENGLISH_FREQ[ch])
        dropped = set(sorted_by_freq[:extra])
        sym_probs: list[float] = []
        for ch in STD_ALPHABET:
            if ch in dropped:
                continue
            p_ch = ENGLISH_FREQ[ch] / 100.0
            k = split_map.get(ch, 1)
            for _ in range(k):
                sym_probs.append(p_ch / k)
        sp = np.array(sym_probs, dtype=np.float64)
        sp /= sp.sum()
        assert len(sp) == 26
        theo_ioc = float((sp ** 2).sum())
        samples = rng.choice(26, size=(n_mc, N), p=sp).astype(np.uint8)
        cnts = (samples[:, :, None] == ALPHABET_VALS[None, None, :]).sum(axis=1)
        iocs = (cnts * (cnts - 1)).sum(axis=1) / (N * (N - 1))
        pval = float((iocs <= k4_ioc).mean())
        print(
            f"[Homophonic {label}] 26-sym theo IoC={theo_ioc:.5f}, "
            f"MC mean={iocs.mean():.5f} +/- {iocs.std():.5f}, P(IoC <= K4)={pval:.4f}"
        )
        return theo_ioc, float(iocs.mean()), pval

    h1_res = simulate_homophonic_ioc({"E": 3, "T": 2, "A": 2, "O": 2, "N": 2}, "E:3,T/A/O/N:2 (+6)")
    h2_res = simulate_homophonic_ioc(
        {"E": 3, "T": 3, "A": 2, "O": 2, "I": 2, "N": 2, "S": 2, "R": 2},
        "E/T:3,A/O/I/N/S/R:2 (+10)",
    )

    # 4. Exhaustive CT->PT homophonic crib constraint check across all transpositions
    total_T = sigmas_arr.shape[0]
    zero_hom_hits: list[tuple[int, str, int, int]] = []  # (idx, desc, distinct_ct, min_conflicts)
    best_hom_cribs = 0
    best_hom_desc = ""
    min_hom_conflicts = 999
    min_hom_desc = ""

    BATCH = 4096
    for start in range(0, total_T, BATCH):
        end = min(start + BATCH, total_T)
        sig_crib = sigmas_arr[start:end][:, CRIB_POS]  # (B, 24)
        m_crib = CT_INT[sig_crib]
        hom_conf = batch_homophonic_ct_to_pt_conflicts(m_crib)
        b_min = int(hom_conf.min())
        if b_min < min_hom_conflicts:
            min_hom_conflicts = b_min
            min_hom_desc = descs[start + int(np.argmin(hom_conf))]
        # Check any 0-conflict hits and also track top few low-conflict hits for exact crib_best
        low_idxs = np.where(hom_conf <= max(1, min_hom_conflicts))[0]
        for li in low_idxs:
            g_idx = start + int(li)
            c_vals = m_crib[li]
            mc = homophonic_max_consistent_cribs(c_vals)
            if mc > best_hom_cribs:
                best_hom_cribs = mc
                best_hom_desc = descs[g_idx]
            if hom_conf[li] == 0:
                distinct_ct = len(set(c_vals.tolist()))
                zero_hom_hits.append((g_idx, descs[g_idx], distinct_ct, 0))

    print(
        f"[Homophonic CT->PT Crib Check across {total_T:,} transpositions] "
        f"0-conflict hits={len(zero_hom_hits)}, min_conflicts={min_hom_conflicts} ({min_hom_desc}), "
        f"best_consistent_cribs={best_hom_cribs}/24 ({best_hom_desc})"
    )
    for g_idx, desc, dct, _ in zero_hom_hits[:10]:
        # Show how many homophones are forced in the 24 cribs alone
        print(
            f"  0-conflict homophonic hit: {desc} | distinct CT in 24 cribs={dct}/26 "
            f"(only {26 - dct} CT symbols left for the 13 non-crib English letters!)"
        )

    return {
        "k4_ioc": k4_ioc,
        "eng_mean": eng_mean,
        "eng_std": eng_std,
        "eng_z": eng_z,
        "eng_pval": eng_pval,
        "h1_res": h1_res,
        "h2_res": h2_res,
        "zero_hom_hits": zero_hom_hits,
        "min_hom_conflicts": min_hom_conflicts,
        "best_hom_cribs": best_hom_cribs,
        "best_hom_desc": best_hom_desc,
    }


# =============================================================================
# Part B: General Periodic Bijection (Quagmire I-IV / ALL (26!)^p) x Transposition
# =============================================================================

def run_part_b(descs: list[str], sigmas_arr: np.ndarray) -> dict:
    print("\n" + "=" * 78)
    print("PART B: General Periodic Bijection (ALL (26!)^p) x Columnar & K3 Rotations")
    print("=" * 78)

    # First verify vectorized periodic_ioc matches k4.periodic_ioc exactly
    for p in PERIODS_IOC:
        ref = periodic_ioc(K4_CIPHERTEXT, p)
        vec = float(batch_periodic_ioc(CT_INT[None, :], p)[0])
        assert abs(ref - vec) < 1e-12, f"periodic_ioc mismatch at p={p}: {ref} vs {vec}"

    # Raw K4 periodic IoC (rules out Trans -> Sub for ALL transpositions!)
    raw_piocs = {p: periodic_ioc(K4_CIPHERTEXT, p) for p in PERIODS_IOC}
    max_raw_p = max(raw_piocs, key=raw_piocs.get)
    print("[Raw K4 periodic IoC (applies to ALL Trans->Sub)]:")
    print("  " + " ".join(f"p={p}:{raw_piocs[p]:.4f}" for p in PERIODS_IOC))
    print(f"  Max raw periodic IoC (p=2..12) = {raw_piocs[max_raw_p]:.5f} at p={max_raw_p} (< 0.060 -> Trans->Sub has 0 IoC spikes)")

    total_T = sigmas_arr.shape[0]
    BATCH = 2048

    # Trackers per period
    max_ioc_by_p: dict[int, tuple[float, str, int]] = {p: (0.0, "", 999) for p in PERIODS_IOC}
    ioc_ge_060_by_p: dict[int, int] = {p: 0 for p in PERIODS_IOC}
    ioc_ge_055_by_p: dict[int, int] = {p: 0 for p in PERIODS_IOC}

    zero_bij_sub_trans_by_p: dict[int, int] = {p: 0 for p in PERIODS_BIJ}
    zero_bij_trans_sub_by_p: dict[int, int] = {p: 0 for p in PERIODS_BIJ}
    min_bij_sub_trans_by_p: dict[int, tuple[int, str]] = {p: (999, "") for p in PERIODS_BIJ}

    # Joint hits: BOTH 0 bijection conflicts (Sub->Trans) AND periodic_ioc >= 0.060 (or >= 0.055)
    joint_060_hits: list[tuple[float, int, str]] = []
    joint_055_hits: list[tuple[float, int, str]] = []
    # Also best periodic IoC among ALL 0-bijection-conflict (Sub->Trans) hits per period
    best_ioc_given_zero_bij: dict[int, tuple[float, str]] = {p: (0.0, "") for p in PERIODS_IOC}

    for start in range(0, total_T, BATCH):
        end = min(start + BATCH, total_T)
        sig_batch = sigmas_arr[start:end]         # (B, 97)
        m_int = CT_INT[sig_batch]                 # (B, 97)
        sig_crib = sig_batch[:, CRIB_POS]         # (B, 24)
        m_crib = CT_INT[sig_crib]                 # (B, 24)

        # p = 1 bijection check (monoalphabetic)
        c1_st = batch_sub_trans_bijection_conflicts(m_crib, 1)
        zero_bij_sub_trans_by_p[1] += int((c1_st == 0).sum())
        m1 = int(c1_st.min())
        if m1 < min_bij_sub_trans_by_p[1][0]:
            min_bij_sub_trans_by_p[1] = (m1, descs[start + int(np.argmin(c1_st))])
        zero_bij_trans_sub_by_p[1] += int((batch_trans_sub_bijection_conflicts(m_crib, sig_crib, 1) == 0).sum())

        # p = 2..12: periodic IoC + bijection conflicts
        for p in PERIODS_IOC:
            pioc = batch_periodic_ioc(m_int, p)
            conf_st = batch_sub_trans_bijection_conflicts(m_crib, p)
            conf_ts = batch_trans_sub_bijection_conflicts(m_crib, sig_crib, p)

            # Max periodic IoC
            b_argmax = int(np.argmax(pioc))
            b_max = float(pioc[b_argmax])
            if b_max > max_ioc_by_p[p][0]:
                max_ioc_by_p[p] = (b_max, descs[start + b_argmax], int(conf_st[b_argmax]))

            ioc_ge_060_by_p[p] += int((pioc >= 0.060).sum())
            ioc_ge_055_by_p[p] += int((pioc >= 0.055).sum())

            # Bijection conflicts
            z_st = conf_st == 0
            z_ts = conf_ts == 0
            zero_bij_sub_trans_by_p[p] += int(z_st.sum())
            zero_bij_trans_sub_by_p[p] += int(z_ts.sum())

            mp = int(conf_st.min())
            if mp < min_bij_sub_trans_by_p[p][0]:
                min_bij_sub_trans_by_p[p] = (mp, descs[start + int(np.argmin(conf_st))])

            # Best periodic IoC among 0-conflict Sub->Trans
            if z_st.any():
                z_iocs = np.where(z_st, pioc, -1.0)
                zi = int(np.argmax(z_iocs))
                zv = float(z_iocs[zi])
                if zv > best_ioc_given_zero_bij[p][0]:
                    best_ioc_given_zero_bij[p] = (zv, descs[start + zi])

                # Joint hits
                both_060 = z_st & (pioc >= 0.060)
                if both_060.any():
                    for idx in np.where(both_060)[0]:
                        joint_060_hits.append((float(pioc[idx]), p, descs[start + int(idx)]))

                both_055 = z_st & (pioc >= 0.055)
                if both_055.any():
                    for idx in np.where(both_055)[0]:
                        joint_055_hits.append((float(pioc[idx]), p, descs[start + int(idx)]))

    joint_060_hits.sort(key=lambda x: x[0], reverse=True)
    joint_055_hits.sort(key=lambda x: x[0], reverse=True)

    print(f"\n[Per-Period Summary across {total_T:,} unique transpositions (Sub->Trans)]")
    print(
        f"{'p':>3} | {'Max pIoC':>8} | {'pIoC>=.060':>10} | {'0-Bij(ST)':>10} | "
        f"{'0-Bij(TS)':>10} | {'BOTH>=.060':>10} | {'E[BOTH]':>8} | {'Best pIoC|0-Bij':>15}"
    )
    print("-" * 93)
    print(
        f"{1:>3} | {'0.03608':>8} | {'0':>10} | {zero_bij_sub_trans_by_p[1]:>10,} | "
        f"{zero_bij_trans_sub_by_p[1]:>10,} | {'0':>10} | {'0.0':>8} | {'-':>15}"
    )
    for p in PERIODS_IOC:
        j60_p = sum(1 for _, hp, _ in joint_060_hits if hp == p)
        exp_both = (ioc_ge_060_by_p[p] * zero_bij_sub_trans_by_p[p]) / total_T
        bi_val, _ = best_ioc_given_zero_bij[p]
        bi_str = f"{bi_val:.5f}" if bi_val > 0 else "-"
        print(
            f"{p:>3} | {max_ioc_by_p[p][0]:>8.5f} | {ioc_ge_060_by_p[p]:>10,} | "
            f"{zero_bij_sub_trans_by_p[p]:>10,} | {zero_bij_trans_sub_by_p[p]:>10,} | "
            f"{j60_p:>10,} | {exp_both:>8.1f} | {bi_str:>15}"
        )

    overall_max_p = max(PERIODS_IOC, key=lambda p: max_ioc_by_p[p][0])
    overall_max_val, overall_max_desc, overall_max_conf = max_ioc_by_p[overall_max_p]

    p2_10_max_p = max(range(2, 11), key=lambda p: max_ioc_by_p[p][0])
    p2_10_max_val, p2_10_max_desc, p2_10_max_conf = max_ioc_by_p[p2_10_max_p]

    joint_060_p2_10 = [h for h in joint_060_hits if h[1] <= 10]
    joint_060_p2_8 = [h for h in joint_060_hits if h[1] <= 8]

    print(f"\nOverall Max periodic IoC (p=2..12): {overall_max_val:.5f} at p={overall_max_p} ({overall_max_desc}, bij_conflicts={overall_max_conf})")
    print(f"Overall Max periodic IoC (p=2..10): {p2_10_max_val:.5f} at p={p2_10_max_p} ({p2_10_max_desc}, bij_conflicts={p2_10_max_conf})")
    print(f"Total (T, p) with pIoC >= 0.060 (p=2..12): {sum(ioc_ge_060_by_p.values()):,}")
    print(f"Total (T, p) passing BOTH 0-bij AND pIoC >= 0.060 (p=2..12): {len(joint_060_hits)} (expected by independence: {sum(ioc_ge_060_by_p[p] * zero_bij_sub_trans_by_p[p] / total_T for p in PERIODS_IOC):.1f})")
    print(f"Total (T, p) passing BOTH 0-bij AND pIoC >= 0.060 (p=2..10): {len(joint_060_p2_10)} (expected by independence: {sum(ioc_ge_060_by_p[p] * zero_bij_sub_trans_by_p[p] / total_T for p in range(2, 11)):.1f})")
    print(f"Total (T, p) passing BOTH 0-bij AND pIoC >= 0.055 (p=2..12): {len(joint_055_hits)}")

    if joint_060_p2_8:
        print("\nJoint hits for p <= 8 (0 bijection conflicts AND periodic_ioc >= 0.060):")
        for val, p, desc in sorted(joint_060_p2_8, key=lambda x: (x[1], -x[0])):
            print(f"  pIoC={val:.5f} | p={p:2d} | {desc}")

    if joint_060_hits:
        print("\nTop 10 joint hits overall (p=2..12):")
        for val, p, desc in joint_060_hits[:10]:
            print(f"  pIoC={val:.5f} | p={p:2d} | {desc}")

    # Null calibration: max periodic_ioc over 20,000 random permutations of K4
    rng = np.random.default_rng(42)
    n_null = 20_000
    rand_m = np.empty((n_null, N), dtype=np.uint8)
    for i in range(n_null):
        rand_m[i] = CT_INT[rng.permutation(N)]
    print(f"\n[Null Calibration: {n_null:,} random permutations of K4]")
    null_max_by_p: dict[int, float] = {}
    null_ge060_rate: dict[int, float] = {}
    for p in PERIODS_IOC:
        n_pioc = batch_periodic_ioc(rand_m, p)
        null_max_by_p[p] = float(n_pioc.max())
        null_ge060_rate[p] = float((n_pioc >= 0.060).mean())
    print("  Null max pIoC : " + " ".join(f"p={p}:{null_max_by_p[p]:.4f}" for p in PERIODS_IOC))
    print("  Null P(>=.060): " + " ".join(f"p={p}:{null_ge060_rate[p]:.4f}" for p in PERIODS_IOC))

    return {
        "total_T": total_T,
        "total_Tp_p2_12": total_T * len(PERIODS_IOC),
        "total_Tp_p1_12": total_T * len(PERIODS_BIJ),
        "max_ioc_by_p": max_ioc_by_p,
        "overall_max": (overall_max_val, overall_max_p, overall_max_desc, overall_max_conf),
        "p2_10_max": (p2_10_max_val, p2_10_max_p, p2_10_max_desc, p2_10_max_conf),
        "ioc_ge_060_by_p": ioc_ge_060_by_p,
        "zero_bij_sub_trans_by_p": zero_bij_sub_trans_by_p,
        "zero_bij_trans_sub_by_p": zero_bij_trans_sub_by_p,
        "joint_060_hits": joint_060_hits,
        "joint_060_p2_10": joint_060_p2_10,
        "joint_055_hits": joint_055_hits,
        "best_ioc_given_zero_bij": best_ioc_given_zero_bij,
        "null_max_by_p": null_max_by_p,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H26: Monoalphabetic / Homophonic / Quagmire IV x Transposition ===")
    descs, sigmas_arr, counts = build_all_transpositions()
    t1 = time.perf_counter()
    print(f"Built {len(descs):,} transpositions in {t1 - t0:.2f}s: {counts}\n")

    res_a = run_part_a(descs, sigmas_arr)
    t2 = time.perf_counter()
    res_b = run_part_b(descs, sigmas_arr)
    t3 = time.perf_counter()

    print("\n" + "=" * 78)
    print(f"Total elapsed time: {t3 - t0:.2f}s (build={t1-t0:.2f}s, PartA={t2-t1:.2f}s, PartB={t3-t2:.2f}s)")
    print("=" * 78)


if __name__ == "__main__":
    main()
