"""Experiment H03: Two-Stage Transposition + Polyalphabetic Substitution for K4.

Tests whether undoing a classical transposition on K4 ciphertext (or applying it
to plaintext crib positions) yields a periodic polyalphabetic cipher
(Vigenere / Beaufort / Variant Beaufort over STD or KRYPTOS, periods 1..20)
consistent with all 24 known cribs, or causes a periodic IoC jump.

Transposition families tested:
  1. Columnar Transposition (exhaustive w=2..8 incomplete/pad-end + w=2..7 complete/pad-start)
  2. Rail Fence (rails 2..20, all phase offsets 0..2*(rails-1)-1)
  3. Route / Matrix Rotations (padded grids for 98, 99, 100 + K3-style double rotations)

Both encryption orders are tested:
  - Sub -> Trans: periodic substitution applied first, then transposition
  - Trans -> Sub: transposition applied first, then periodic substitution
And both transposition directions (forward and inverse).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
from pathlib import Path
import random
import sys
import time
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    monogram_log_likelihood,
    periodic_ioc,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)
PERIODS = tuple(range(1, 21))

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}

# Precompute integer arrays for CT and crib PT under each alphabet
CT_INT: dict[str, np.ndarray] = {}
PT_CRIB_INT: dict[str, np.ndarray] = {}
for _aname, _alpha in ALPHABETS.items():
    _idx = {ch: i for i, ch in enumerate(_alpha)}
    CT_INT[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    PT_CRIB_INT[_aname] = np.array(
        [_idx[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16
    )

# Precompute residue groupings for Sub -> Trans (where coset = crib_pos % p)
SUB_TRANS_GROUPS: dict[int, list[np.ndarray]] = {}
for _p in PERIODS:
    _groups: list[np.ndarray] = []
    for _r in range(_p):
        _idxs = np.where((CRIB_POS % _p) == _r)[0]
        if len(_idxs) > 0:
            _groups.append(_idxs)
    SUB_TRANS_GROUPS[_p] = _groups


@dataclass
class Hit:
    family: str
    desc: str
    order: str        # "Sub->Trans" or "Trans->Sub"
    alphabet: str     # "STD" or "KRYPTOS"
    mode: str         # "vigenere/variant" or "beaufort"
    period: int
    matches: int
    occupied_residues: int
    excess: int       # matches - occupied_residues
    sigma: list[int]  # full 97-char mapping: M[i] = C[sigma[i]]


def invert_perm(perm: list[int]) -> list[int]:
    """Return inverse permutation inv such that inv[perm[j]] = j."""
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def decrypt_candidate(
    sigma: list[int],
    order: str,
    alphabet_name: str,
    mode: str,
    period: int,
) -> tuple[str, str, str]:
    """Reconstruct best-fit periodic key and decrypt K4 for a given transposition.

    Returns (key_str, plaintext, concrete_mode).
    Note: for mode == 'vigenere/variant', returns Vigenere decryption (Variant
    Beaufort yields the exact same plaintext with negated key).
    """
    alpha = ALPHABETS[alphabet_name]
    idx_map = {ch: i for i, ch in enumerate(alpha)}
    ct = K4_CIPHERTEXT

    # Recover best key letter for each residue 0..period-1
    votes: list[list[int]] = [[0] * 26 for _ in range(period)]
    for pos, p_ch in CRIB_CHARS.items():
        c_ch = ct[sigma[pos]]
        c_val = idx_map[c_ch]
        p_val = idx_map[p_ch]
        if mode == "beaufort":
            k_val = (c_val + p_val) % 26
        else:
            k_val = (c_val - p_val) % 26
        res = (pos % period) if order == "Sub->Trans" else (sigma[pos] % period)
        votes[res][k_val] += 1

    key_chars = [alpha[int(np.argmax(v))] for v in votes]
    key_str = "".join(key_chars)

    decrypt_fn = beaufort_decrypt if mode == "beaufort" else vigenere_decrypt
    concrete_mode = "beaufort" if mode == "beaufort" else "vigenere"

    if order == "Sub->Trans":
        # Undo Trans first: M[i] = C[sigma[i]], then undo Sub on M
        m_text = "".join(ct[sigma[i]] for i in range(N))
        pt = decrypt_fn(m_text, key_str, alphabet=alpha)
    else:
        # Undo Sub first on C, then undo Trans: P[i] = M[sigma[i]]
        m_text = decrypt_fn(ct, key_str, alphabet=alpha)
        pt = "".join(m_text[sigma[i]] for i in range(N))

    return key_str, pt, concrete_mode


def score_sub_then_trans_batch(
    keys_batch: np.ndarray,
    period: int,
) -> tuple[np.ndarray, int]:
    """Compute max crib matches for each row in keys_batch (B, 24) under Sub->Trans.

    Returns (matches_array of shape (B,), num_occupied_residues).
    """
    groups = SUB_TRANS_GROUPS[period]
    B = keys_batch.shape[0]
    total = np.zeros(B, dtype=np.int16)
    for g in groups:
        k = len(g)
        if k == 1:
            total += 1
        elif k == 2:
            total += 1 + (keys_batch[:, g[0]] == keys_batch[:, g[1]])
        else:
            sub = keys_batch[:, g]  # (B, k)
            # Pairwise equality counts per element in group
            eq_counts = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
            total += eq_counts.max(axis=1)
    return total, len(groups)


def score_trans_then_sub_batch(
    keys_batch: np.ndarray,
    sigmas_crib: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute max crib matches and occupied residue count for Trans->Sub.

    keys_batch: (B, 24) int16 in 0..25
    sigmas_crib: (B, 24) int32 in 0..96
    Returns (matches (B,), occupied_residues (B,)).
    """
    B = keys_batch.shape[0]
    if period == 1:
        eq_counts = (keys_batch[:, :, None] == keys_batch[:, None, :]).sum(axis=2)
        return eq_counts.max(axis=1).astype(np.int16), np.ones(B, dtype=np.int16)

    R = (sigmas_crib % period).astype(np.int16)  # (B, 24)
    codes = R * 26 + keys_batch                  # (B, 24)
    # Count occurrences of each (residue, key) pair within each row
    code_counts = (codes[:, :, None] == codes[:, None, :]).sum(axis=2)  # (B, 24)

    total = np.zeros(B, dtype=np.int16)
    occupied = np.zeros(B, dtype=np.int16)
    for r in range(period):
        mask = R == r
        has_r = mask.any(axis=1)
        occupied += has_r
        # Max count among positions with residue r (0 if none)
        r_max = np.where(mask, code_counts, 0).max(axis=1)
        total += r_max
    return total, occupied


class Tracker:
    """Tracks best overall hits, well-constrained hits (p <= 12), and 24/24 hits."""

    def __init__(self) -> None:
        self.best_overall: Hit | None = None
        self.best_p12: Hit | None = None
        self.best_excess: Hit | None = None
        self.perfect_hits: list[Hit] = []
        self.family_best: dict[str, Hit] = {}
        self.family_best_p12: dict[str, Hit] = {}
        self.total_transpositions_tested: int = 0
        self.total_configs_tested: int = 0

    def _is_better(self, cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.matches, cand.excess, -cand.period) > (
            cur.matches,
            cur.excess,
            -cur.period,
        )

    def _is_better_excess(self, cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.excess, cand.matches, -cand.period) > (
            cur.excess,
            cur.matches,
            -cur.period,
        )

    def update(self, hit: Hit) -> None:
        if self._is_better(hit, self.best_overall):
            self.best_overall = hit
        if hit.period <= 12 and self._is_better(hit, self.best_p12):
            self.best_p12 = hit
        if self._is_better_excess(hit, self.best_excess):
            self.best_excess = hit
        if self._is_better(hit, self.family_best.get(hit.family)):
            self.family_best[hit.family] = hit
        if hit.period <= 12 and self._is_better(hit, self.family_best_p12.get(hit.family)):
            self.family_best_p12[hit.family] = hit
        if hit.matches == NUM_CRIBS and len(self.perfect_hits) < 50:
            self.perfect_hits.append(hit)


def evaluate_batch(
    family: str,
    descs: list[str],
    sigmas_full: list[list[int]],
    tracker: Tracker,
) -> None:
    """Evaluate a batch of transpositions across both orders, alphabets, modes, periods."""
    B = len(sigmas_full)
    if B == 0:
        return
    tracker.total_transpositions_tested += B
    # 2 orders * 2 alphabets * 3 modes (vig/var/beau) * 20 periods
    tracker.total_configs_tested += B * 2 * 2 * 3 * len(PERIODS)

    sigmas_arr = np.array(sigmas_full, dtype=np.int32)
    sigmas_crib = sigmas_arr[:, CRIB_POS]  # (B, 24)

    for alpha_name in ("STD", "KRYPTOS"):
        c_mapped = CT_INT[alpha_name][sigmas_crib]  # (B, 24)
        p_crib = PT_CRIB_INT[alpha_name]            # (24,)
        keys_vig = (c_mapped - p_crib) % 26
        keys_beau = (c_mapped + p_crib) % 26

        for mode_name, keys_batch in (
            ("vigenere/variant", keys_vig),
            ("beaufort", keys_beau),
        ):
            # --- Order A: Sub -> Trans ---
            for period in PERIODS:
                matches, occ = score_sub_then_trans_batch(keys_batch, period)
                best_idx = int(np.argmax(matches))
                best_m = int(matches[best_idx])
                hit = Hit(
                    family=family,
                    desc=descs[best_idx],
                    order="Sub->Trans",
                    alphabet=alpha_name,
                    mode=mode_name,
                    period=period,
                    matches=best_m,
                    occupied_residues=occ,
                    excess=best_m - occ,
                    sigma=sigmas_full[best_idx],
                )
                tracker.update(hit)
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        if int(idx) != best_idx:
                            tracker.update(
                                Hit(
                                    family=family,
                                    desc=descs[int(idx)],
                                    order="Sub->Trans",
                                    alphabet=alpha_name,
                                    mode=mode_name,
                                    period=period,
                                    matches=NUM_CRIBS,
                                    occupied_residues=occ,
                                    excess=NUM_CRIBS - occ,
                                    sigma=sigmas_full[int(idx)],
                                )
                            )

            # --- Order B: Trans -> Sub ---
            for period in PERIODS:
                matches, occ_arr = score_trans_then_sub_batch(
                    keys_batch, sigmas_crib, period
                )
                excess_arr = matches - occ_arr
                # Track best by matches
                best_idx = int(np.argmax(matches * 32 + excess_arr))
                best_m = int(matches[best_idx])
                best_occ = int(occ_arr[best_idx])
                tracker.update(
                    Hit(
                        family=family,
                        desc=descs[best_idx],
                        order="Trans->Sub",
                        alphabet=alpha_name,
                        mode=mode_name,
                        period=period,
                        matches=best_m,
                        occupied_residues=best_occ,
                        excess=best_m - best_occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                # Also track best by excess (in case another row has much lower occupied_residues)
                best_ex_idx = int(np.argmax(excess_arr * 32 + matches))
                if best_ex_idx != best_idx:
                    em = int(matches[best_ex_idx])
                    eocc = int(occ_arr[best_ex_idx])
                    tracker.update(
                        Hit(
                            family=family,
                            desc=descs[best_ex_idx],
                            order="Trans->Sub",
                            alphabet=alpha_name,
                            mode=mode_name,
                            period=period,
                            matches=em,
                            occupied_residues=eocc,
                            excess=em - eocc,
                            sigma=sigmas_full[best_ex_idx],
                        )
                    )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
                            tracker.update(
                                Hit(
                                    family=family,
                                    desc=descs[i_int],
                                    order="Trans->Sub",
                                    alphabet=alpha_name,
                                    mode=mode_name,
                                    period=period,
                                    matches=NUM_CRIBS,
                                    occupied_residues=int(occ_arr[i_int]),
                                    excess=NUM_CRIBS - int(occ_arr[i_int]),
                                    sigma=sigmas_full[i_int],
                                )
                            )


# =============================================================================
# 1. Columnar Transposition
# =============================================================================

def columnar_pi(
    width: int,
    col_order: tuple[int, ...],
    length: int = N,
    pad_start: bool = False,
) -> list[int]:
    """Build gather permutation pi for columnar transposition.

    - pad_start=False: standard incomplete columnar (equivalent to complete columnar
      padded at the end with nulls stripped).
    - pad_start=True: complete columnar padded at the start with nulls stripped.
    Output[j] = Input[pi[j]].
    """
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


def run_columnar(tracker: Tracker) -> dict[str, int]:
    """Run exhaustive columnar w=2..8 (incomplete/pad-end) + w=2..7 (complete/pad-start)."""
    counts: dict[str, int] = {}
    batch_descs: list[str] = []
    batch_sigmas: list[list[int]] = []
    BATCH_SIZE = 2048

    def flush() -> None:
        if batch_sigmas:
            evaluate_batch("Columnar", batch_descs, batch_sigmas, tracker)
            batch_descs.clear()
            batch_sigmas.clear()

    # w = 2..8 exhaustive (incomplete / pad-end)
    for w in range(2, 9):
        w_count = 0
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm, pad_start=False)
            sigma = invert_perm(pi)
            batch_descs.append(f"col_w{w}_fwd_{perm}")
            batch_sigmas.append(sigma)
            batch_descs.append(f"col_w{w}_inv_{perm}")
            batch_sigmas.append(pi)
            w_count += 2
            if len(batch_sigmas) >= BATCH_SIZE:
                flush()
        flush()
        counts[f"w={w}"] = w_count

    # w = 2..7 exhaustive (complete / pad-start)
    pad_start_count = 0
    for w in range(2, 8):
        if N % w == 0:
            continue
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm, pad_start=True)
            sigma = invert_perm(pi)
            batch_descs.append(f"col_padstart_w{w}_fwd_{perm}")
            batch_sigmas.append(sigma)
            batch_descs.append(f"col_padstart_w{w}_inv_{perm}")
            batch_sigmas.append(pi)
            pad_start_count += 2
            if len(batch_sigmas) >= BATCH_SIZE:
                flush()
    flush()
    counts["w=2..7 (pad-start)"] = pad_start_count
    return counts


# =============================================================================
# 2. Rail Fence
# =============================================================================

def rail_fence_pi(rails: int, offset: int, length: int = N) -> list[int]:
    """Build gather permutation pi for Rail Fence cipher."""
    cycle = 2 * (rails - 1)
    buckets: list[list[int]] = [[] for _ in range(rails)]
    for i in range(length):
        phase = (i + offset) % cycle
        rail = phase if phase < rails else cycle - phase
        buckets[rail].append(i)
    return [idx for b in buckets for idx in b]


def run_rail_fence(tracker: Tracker) -> int:
    """Test Rail Fence for rails 2..20 and all phase offsets 0..2*(rails-1)-1."""
    descs: list[str] = []
    sigmas: list[list[int]] = []
    for rails in range(2, 21):
        cycle = 2 * (rails - 1)
        for offset in range(cycle):
            pi = rail_fence_pi(rails, offset)
            sigma = invert_perm(pi)
            descs.append(f"rail_r{rails}_o{offset}_fwd")
            sigmas.append(sigma)
            descs.append(f"rail_r{rails}_o{offset}_inv")
            sigmas.append(pi)
    evaluate_batch("RailFence", descs, sigmas, tracker)
    return len(sigmas)


# =============================================================================
# 3. Route / Matrix Rotations (including K3-style double rotations)
# =============================================================================

def _spiral_coords(h: int, w: int, clockwise: bool = True) -> list[tuple[int, int]]:
    """Return coordinates visiting an h x w grid in inward spiral order."""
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
    """Generate classical route coordinate sequences for an h x w grid."""
    routes: dict[str, list[tuple[int, int]]] = {}
    # 90 deg CW: read columns bottom-to-top, left-to-right
    routes["rot90_cw"] = [(r, c) for c in range(w) for r in range(h - 1, -1, -1)]
    # 90 deg CCW: read columns top-to-bottom, right-to-left
    routes["rot90_ccw"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h)]
    # 180 deg
    routes["rot180"] = [(r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1)]
    # Standard column-major (transpose)
    routes["col_tb_lr"] = [(r, c) for c in range(w) for r in range(h)]
    # Column-major bottom-to-top, right-to-left
    routes["col_bt_rl"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1)]
    # Row boustrophedon (snake)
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
    # Column boustrophedon (snake)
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
    # Spirals
    sp_cw = _spiral_coords(h, w, clockwise=True)
    sp_ccw = _spiral_coords(h, w, clockwise=False)
    routes["spiral_cw_in"] = sp_cw
    routes["spiral_ccw_in"] = sp_ccw
    routes["spiral_cw_out"] = list(reversed(sp_cw))
    routes["spiral_ccw_out"] = list(reversed(sp_ccw))
    # Diagonals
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
    """Place 0..length-1 into h x w grid (padded at end or start) and read via coords."""
    total = h * w
    pad = total - length
    if pad_pos == "end":
        cells = list(range(length)) + [-1] * pad
    else:
        cells = [-1] * pad + list(range(length))
    pi: list[int] = []
    for r, c in coords:
        val = cells[r * w + c]
        if val != -1:
            pi.append(val)
    return pi


def compose_pi(pi2: list[int], pi1: list[int]) -> list[int]:
    """Compose two gather permutations: apply pi1 first, then pi2."""
    return [pi1[j] for j in pi2]


def run_route_matrix(
    tracker: Tracker,
) -> tuple[int, list[tuple[float, int, str]], list[tuple[float, int, str]]]:
    """Test Route/Matrix rotations and K3-style double rotations, plus periodic IoC scan."""
    shapes_by_size: dict[int, list[tuple[int, int]]] = {
        98: [(7, 14), (14, 7)],
        99: [(9, 11), (11, 9)],
        100: [(10, 10), (5, 20), (20, 5), (4, 25), (25, 4)],
    }

    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen_sigmas: set[tuple[int, ...]] = set()

    def add_perm(desc: str, pi: list[int]) -> None:
        sigma = invert_perm(pi)
        t_sig = tuple(sigma)
        if t_sig not in seen_sigmas:
            seen_sigmas.add(t_sig)
            descs.append(f"{desc}_fwd")
            sigmas.append(sigma)
        t_pi = tuple(pi)
        if t_pi not in seen_sigmas:
            seen_sigmas.add(t_pi)
            descs.append(f"{desc}_inv")
            sigmas.append(pi)

    # Single-stage routes
    single_rot_pis: dict[int, list[tuple[str, list[int]]]] = {98: [], 99: [], 100: []}
    for size, shapes in shapes_by_size.items():
        for h, w in shapes:
            routes = grid_routes(h, w)
            for pad_pos in ("end", "start"):
                for rname, coords in routes.items():
                    pi = route_pi(h, w, coords, pad_pos=pad_pos)
                    label = f"grid_{h}x{w}_{rname}_pad{pad_pos}"
                    add_perm(label, pi)
                    if rname in ("rot90_cw", "rot90_ccw", "col_tb_lr", "spiral_cw_in"):
                        single_rot_pis[size].append((f"{h}x{w}_{rname}_{pad_pos}", pi))

    # K3-style two-stage matrix rotations within each padded size
    for size, rot_list in single_rot_pis.items():
        for name1, pi1 in rot_list:
            for name2, pi2 in rot_list:
                comp = compose_pi(pi2, pi1)
                add_perm(f"double{size}_{name1}_then_{name2}", comp)

    evaluate_batch("RouteMatrix", descs, sigmas, tracker)

    # Periodic IoC scan on every unique route transposition (for Sub->Trans signal)
    baseline_iocs = {p: periodic_ioc(K4_CIPHERTEXT, p) for p in PERIODS}
    top_ioc_all: list[tuple[float, int, str]] = []
    top_ioc_p12: list[tuple[float, int, str]] = []
    for desc, sigma in zip(descs, sigmas):
        m_text = "".join(K4_CIPHERTEXT[sigma[i]] for i in range(N))
        for p in PERIODS:
            val = periodic_ioc(m_text, p)
            if len(top_ioc_all) < 5 or val > top_ioc_all[-1][0]:
                top_ioc_all.append((val, p, desc))
                top_ioc_all.sort(key=lambda x: x[0], reverse=True)
                if len(top_ioc_all) > 5:
                    top_ioc_all.pop()
            if p <= 12 and (len(top_ioc_p12) < 5 or val > top_ioc_p12[-1][0]):
                top_ioc_p12.append((val, p, desc))
                top_ioc_p12.sort(key=lambda x: x[0], reverse=True)
                if len(top_ioc_p12) > 5:
                    top_ioc_p12.pop()

    print(
        f"  [RouteMatrix] Baseline K4 max periodic IoC (p=1..20): "
        f"{max(baseline_iocs.values()):.5f} at p={max(baseline_iocs, key=baseline_iocs.get)}"
    )
    return len(sigmas), top_ioc_all, top_ioc_p12


def format_hit(hit: Hit) -> str:
    key, pt, cmode = decrypt_candidate(
        hit.sigma, hit.order, hit.alphabet, hit.mode, hit.period
    )
    m_check, tot = check_cribs(pt)
    ioc = index_of_coincidence(pt)
    chi2 = chi_squared_english(pt)
    ll = monogram_log_likelihood(pt)
    return (
        f"[{hit.family}] {hit.desc} | {hit.order} | {hit.alphabet} {hit.mode} | "
        f"p={hit.period} | cribs={hit.matches}/{tot} (verify={m_check}/{tot}, "
        f"occ={hit.occupied_residues}, excess=+{hit.excess}) | "
        f"IoC={ioc:.4f} chi2={chi2:.1f} ll={ll:.3f} | key={key} | "
        f"PT={pt[:45]}..."
    )


def main() -> None:
    t0 = time.perf_counter()
    tracker = Tracker()

    print("=== Experiment H03: Two-Stage Transposition + Polyalphabetic Substitution ===")

    t1 = time.perf_counter()
    col_counts = run_columnar(tracker)
    t2 = time.perf_counter()
    print(f"[1] Columnar done in {t2 - t1:.2f}s: {col_counts}")

    rf_count = run_rail_fence(tracker)
    t3 = time.perf_counter()
    print(f"[2] Rail Fence done in {t3 - t2:.2f}s: {rf_count} transpositions")

    rm_count, top_ioc_all, top_ioc_p12 = run_route_matrix(tracker)
    t4 = time.perf_counter()
    print(f"[3] Route / Matrix done in {t4 - t3:.2f}s: {rm_count} unique transpositions")

    print("\n--- Summary ---")
    print(f"Total transpositions tested : {tracker.total_transpositions_tested:,}")
    print(f"Total cipher configs tested : {tracker.total_configs_tested:,}")
    print(f"Total elapsed time          : {t4 - t0:.2f}s")

    print("\n--- Best Hits by Family (all periods p=1..20) ---")
    for fam, h in tracker.family_best.items():
        print(" ", format_hit(h))

    print("\n--- Best Hits by Family (well-constrained p=1..12) ---")
    for fam, h in tracker.family_best_p12.items():
        print(" ", format_hit(h))

    print("\n--- Overall Best ---")
    if tracker.best_overall:
        print("  Overall best (p=1..20):", format_hit(tracker.best_overall))
    if tracker.best_p12:
        print("  Best p<=12            :", format_hit(tracker.best_p12))
    if tracker.best_excess:
        print("  Best excess           :", format_hit(tracker.best_excess))

    print(f"\n--- Perfect 24/24 Hits: {len(tracker.perfect_hits)} ---")
    for h in tracker.perfect_hits[:10]:
        print(" ", format_hit(h))

    print("\n--- Top 5 Periodic IoC in Route/Matrix (p=1..12, meaningful cosets) ---")
    for val, p, desc in top_ioc_p12:
        print(f"  IoC={val:.5f} at p={p:2d} | {desc}")

    print("\n--- Top 5 Periodic IoC in Route/Matrix (p=1..20, incl. small cosets) ---")
    for val, p, desc in top_ioc_all:
        print(f"  IoC={val:.5f} at p={p:2d} | {desc}")


if __name__ == "__main__":
    main()
