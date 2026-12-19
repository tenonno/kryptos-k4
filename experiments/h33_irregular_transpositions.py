"""Experiment H33: Irregular & Non-Columnar Transpositions x Polyalphabetic Substitution.

Tests 4 genuinely untested irregular transposition families combined with Pure +
Periodic Polyalphabetic Substitution (p = 1..15, STD / KRYPTOS x Vigenere /
Beaufort / Variant Beaufort, both Sub->Trans and Trans->Sub):

  A. Amsco Transposition: alternating 1-char and 2-char cells per column,
     starting with 1 or 2, checkerboard (standard ACA) and sequential (even w),
     all w! permutations for w = 3..7, plus Kryptos keywords for w = 7..14.
  B. Swagman Transposition: Latin-square-style irregular row/column shift
     transposition (horizontal-by-col, horizontal-by-row, and vertical-by-col),
     all Latin squares for n = 3 (12) and n = 4 (576), structured + random
     Latin squares for n = 5..7, plus Kryptos keyword Latin squares (w = 4..14).
  C. Incomplete Width w = 2..31 Rectangular Routes (NO padding): exact 97-char
     incomplete grids for every width w = 2..31, reading by columns, reversed
     rows/cols, boustrophedon rows/cols, diagonals/anti-diagonals, and spirals
     CW/CCW (inward & outward), both forward and inverse directions.
  D. Fleissner Turning Grille Simulated Annealing: 10x10 (25 independent 4-way
     orbits, 3 nulls) and 7x7 x 2 (24 independent & 12 shared 4-way orbits,
     1 null), optimizing crib consistency + periodic IoC (p = 1..12).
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
    check_cribs,
    index_of_coincidence,
    periodic_ioc,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_POS_LIST = [int(p) for p in CRIB_POS]
NUM_CRIBS = len(CRIB_POS)
PERIODS = tuple(range(1, 16))

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}

CT_INT: dict[str, np.ndarray] = {}
PT_CRIB_INT: dict[str, np.ndarray] = {}
for _aname, _alpha in ALPHABETS.items():
    _idx = {ch: i for i, ch in enumerate(_alpha)}
    CT_INT[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    PT_CRIB_INT[_aname] = np.array(
        [_idx[CRIB_CHARS[p]] for p in CRIB_POS_LIST], dtype=np.int16
    )

# Precompute residue groupings for Sub->Trans (coset = crib_pos % p)
SUB_TRANS_GROUPS: dict[int, list[np.ndarray]] = {}
SUB_TRANS_GROUPS_PY: dict[int, list[list[int]]] = {}
for _p in PERIODS:
    SUB_TRANS_GROUPS[_p] = [
        np.where((CRIB_POS % _p) == _r)[0]
        for _r in range(_p)
        if np.any((CRIB_POS % _p) == _r)
    ]
    SUB_TRANS_GROUPS_PY[_p] = [g.tolist() for g in SUB_TRANS_GROUPS[_p]]


@dataclass
class Hit:
    family: str
    desc: str
    order: str          # "Sub->Trans", "Trans->Sub", or "Pure"
    alphabet: str       # "STD", "KRYPTOS", or "NONE"
    mode: str           # "vigenere/variant", "beaufort", or "identity"
    period: int
    matches: int
    occupied_residues: int
    excess: int
    sigma: list[int]    # M[i] = C[sigma[i]]


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def verify_perm(perm: list[int], length: int = N) -> None:
    if len(perm) != length or len(set(perm)) != length:
        raise ValueError(f"Invalid permutation of length {len(perm)} (expected {length})")
    if min(perm) != 0 or max(perm) != length - 1:
        raise ValueError("Permutation values out of range")


def keyword_to_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> list[int]:
    """Stable alphabetical column read-out order (0..w-1) for a keyword."""
    rank_map = {ch: i for i, ch in enumerate(alphabet)}
    indexed = [(rank_map[ch], i) for i, ch in enumerate(keyword.upper())]
    indexed.sort()
    return [i for _, i in indexed]


def decrypt_candidate(hit: Hit, ct: str = K4_CIPHERTEXT) -> tuple[str, str]:
    """Reconstruct best-fit periodic key and decrypt `ct` for a Hit."""
    sigma = hit.sigma
    if hit.order == "Pure":
        pt = "".join(ct[sigma[i]] for i in range(N))
        return "-", pt

    alpha = ALPHABETS[hit.alphabet]
    idx = {ch: i for i, ch in enumerate(alpha)}

    votes: list[list[int]] = [[0] * 26 for _ in range(hit.period)]
    for pos, p_ch in CRIB_CHARS.items():
        c_val = idx[ct[sigma[pos]]]
        p_val = idx[p_ch]
        k_val = (c_val + p_val) % 26 if hit.mode == "beaufort" else (c_val - p_val) % 26
        res = (pos % hit.period) if hit.order == "Sub->Trans" else (sigma[pos] % hit.period)
        votes[res][k_val] += 1

    key_vals = [int(np.argmax(v)) for v in votes]
    key_str = "".join(alpha[k] for k in key_vals)

    def _dec(text: str) -> str:
        out = []
        for i, ch in enumerate(text):
            cv = idx[ch]
            kv = key_vals[i % hit.period]
            pv = (kv - cv) % 26 if hit.mode == "beaufort" else (cv - kv) % 26
            out.append(alpha[pv])
        return "".join(out)

    if hit.order == "Sub->Trans":
        m_text = "".join(ct[sigma[i]] for i in range(N))
        pt = _dec(m_text)
    else:
        m_text = _dec(ct)
        pt = "".join(m_text[sigma[i]] for i in range(N))

    return key_str, pt


# =============================================================================
# Vectorized Scoring & Tracking
# =============================================================================

def score_sub_then_trans_batch(
    keys_batch: np.ndarray, period: int
) -> tuple[np.ndarray, int]:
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
            sub = keys_batch[:, g]
            eq_counts = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
            total += eq_counts.max(axis=1)
    return total, len(groups)


def score_trans_then_sub_batch(
    keys_batch: np.ndarray, sigmas_crib: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray]:
    B = keys_batch.shape[0]
    if period == 1:
        eq_counts = (keys_batch[:, :, None] == keys_batch[:, None, :]).sum(axis=2)
        return eq_counts.max(axis=1).astype(np.int16), np.ones(B, dtype=np.int16)

    R = (sigmas_crib % period).astype(np.int16)
    codes = R * 26 + keys_batch
    code_counts = (codes[:, :, None] == codes[:, None, :]).sum(axis=2)

    total = np.zeros(B, dtype=np.int16)
    occupied = np.zeros(B, dtype=np.int16)
    for r in range(period):
        mask = R == r
        occupied += mask.any(axis=1)
        total += np.where(mask, code_counts, 0).max(axis=1)
    return total, occupied


class Tracker:
    def __init__(self) -> None:
        self.best_overall: Hit | None = None
        self.best_excess: Hit | None = None
        self.best_pure: Hit | None = None
        self.family_best: dict[str, Hit] = {}
        self.family_best_excess: dict[str, Hit] = {}
        self.family_best_pure: dict[str, Hit] = {}
        self.family_best_pioc: dict[str, tuple[float, int, str]] = {}
        self.family_perms: dict[str, int] = {}
        self.family_configs: dict[str, int] = {}
        self.perfect_hits: list[Hit] = []
        self.total_perms: int = 0
        self.total_configs: int = 0

    @staticmethod
    def _better(cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.matches, cand.excess, -cand.period) > (
            cur.matches,
            cur.excess,
            -cur.period,
        )

    @staticmethod
    def _better_excess(cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.excess, cand.matches, -cand.period) > (
            cur.excess,
            cur.matches,
            -cur.period,
        )

    def update(self, hit: Hit) -> None:
        if hit.order == "Pure":
            if self._better(hit, self.best_pure):
                self.best_pure = hit
            if self._better(hit, self.family_best_pure.get(hit.family)):
                self.family_best_pure[hit.family] = hit
        if self._better(hit, self.best_overall):
            self.best_overall = hit
        if self._better_excess(hit, self.best_excess):
            self.best_excess = hit
        if self._better(hit, self.family_best.get(hit.family)):
            self.family_best[hit.family] = hit
        if self._better_excess(hit, self.family_best_excess.get(hit.family)):
            self.family_best_excess[hit.family] = hit
        if hit.matches == NUM_CRIBS and len(self.perfect_hits) < 50:
            self.perfect_hits.append(hit)


def check_periodic_ioc_batch(
    family: str,
    descs: list[str],
    sigmas_arr: np.ndarray,
    tracker: Tracker,
    ct_int_std: np.ndarray = CT_INT["STD"],
) -> None:
    """Vectorized periodic IoC check on M[i] = C[sigma[i]] for p = 2..15."""
    B = sigmas_arr.shape[0]
    m_int = ct_int_std[sigmas_arr]  # (B, 97)
    best_val, best_p, best_desc = tracker.family_best_pioc.get(family, (0.0, 0, ""))
    for p in range(2, 16):
        coset_iocs = np.zeros(B, dtype=np.float64)
        for r in range(p):
            col = m_int[:, r::p]
            L = col.shape[1]
            eq = (col[:, :, None] == col[:, None, :]).sum(axis=(1, 2)) - L
            coset_iocs += eq / (L * (L - 1))
        mean_ioc = coset_iocs / p
        idx = int(np.argmax(mean_ioc))
        val = float(mean_ioc[idx])
        if val > best_val:
            best_val = val
            best_p = p
            best_desc = descs[idx]
    tracker.family_best_pioc[family] = (best_val, best_p, best_desc)


def evaluate_batch(
    family: str,
    descs: list[str],
    sigmas: list[list[int]],
    tracker: Tracker,
    ct_int_map: dict[str, np.ndarray] = CT_INT,
    check_pioc: bool = True,
) -> None:
    """Evaluate a batch of decryption permutations against Pure + Periodic Poly Sub."""
    B = len(sigmas)
    if B == 0:
        return
    sigmas_arr = np.asarray(sigmas, dtype=np.int32)  # (B, 97)
    sigmas_crib = sigmas_arr[:, CRIB_POS]            # (B, 24)

    # 1. Pure transposition (no substitution)
    c_std = ct_int_map["STD"][sigmas_crib]
    pure_matches = (c_std == PT_CRIB_INT["STD"][None, :]).sum(axis=1)
    best_i = int(np.argmax(pure_matches))
    pm = int(pure_matches[best_i])
    tracker.update(
        Hit(
            family=family,
            desc=descs[best_i],
            order="Pure",
            alphabet="NONE",
            mode="identity",
            period=0,
            matches=pm,
            occupied_residues=0,
            excess=pm,
            sigma=sigmas[best_i],
        )
    )

    # 2. Periodic polyalphabetic substitution:
    # 2 alphabets (STD, KRYPTOS) x 3 modes (Vig/Var algebraically identical + Beau)
    # x 2 orders (Sub->Trans, Trans->Sub) x 15 periods (p = 1..15)
    # Note: Vig and Var have K_var = -K_vig mod 26 -> identical consistency counts.
    configs_per_perm = 1 + 2 * 3 * 2 * len(PERIODS)  # 181 named cipher configs per perm

    for aname in ("STD", "KRYPTOS"):
        c_crib = ct_int_map[aname][sigmas_crib]
        p_crib = PT_CRIB_INT[aname][None, :]
        key_modes = (
            ("vigenere/variant", (c_crib - p_crib) % 26),
            ("beaufort", (c_crib + p_crib) % 26),
        )
        for mode_name, keys_batch in key_modes:
            for p in PERIODS:
                # Sub -> Trans
                m_st, occ_st = score_sub_then_trans_batch(keys_batch, p)
                bi = int(np.argmax(m_st))
                mv = int(m_st[bi])
                tracker.update(
                    Hit(
                        family=family,
                        desc=descs[bi],
                        order="Sub->Trans",
                        alphabet=aname,
                        mode=mode_name,
                        period=p,
                        matches=mv,
                        occupied_residues=occ_st,
                        excess=mv - occ_st,
                        sigma=sigmas[bi],
                    )
                )

                # Trans -> Sub
                m_ts, occ_ts = score_trans_then_sub_batch(keys_batch, sigmas_crib, p)
                ex_ts = m_ts - occ_ts
                # Track best by matches and best by excess
                for bi in {int(np.argmax(m_ts)), int(np.argmax(ex_ts))}:
                    mv = int(m_ts[bi])
                    ov = int(occ_ts[bi])
                    tracker.update(
                        Hit(
                            family=family,
                            desc=descs[bi],
                            order="Trans->Sub",
                            alphabet=aname,
                            mode=mode_name,
                            period=p,
                            matches=mv,
                            occupied_residues=ov,
                            excess=mv - ov,
                            sigma=sigmas[bi],
                        )
                    )

    if check_pioc:
        check_periodic_ioc_batch(family, descs, sigmas_arr, tracker, ct_int_map["STD"])

    tracker.total_perms += B
    tracker.total_configs += B * configs_per_perm
    tracker.family_perms[family] = tracker.family_perms.get(family, 0) + B
    tracker.family_configs[family] = (
        tracker.family_configs.get(family, 0) + B * configs_per_perm
    )


def evaluate_stream(
    family: str,
    items: Iterable[tuple[str, list[int]]],
    tracker: Tracker,
    batch_size: int = 256,
    dedup: bool = True,
) -> None:
    seen: set[tuple[int, ...]] = set()
    descs: list[str] = []
    sigmas: list[list[int]] = []
    for desc, sigma in items:
        if dedup:
            key = tuple(sigma)
            if key in seen:
                continue
            seen.add(key)
        descs.append(desc)
        sigmas.append(sigma)
        if len(sigmas) >= batch_size:
            evaluate_batch(family, descs, sigmas, tracker)
            descs.clear()
            sigmas.clear()
    if sigmas:
        evaluate_batch(family, descs, sigmas, tracker)


# =============================================================================
# Shared Keyword Lists
# =============================================================================

KRYPTOS_KEYWORDS_7_14: list[str] = [
    "KRYPTOS",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "WEBSTER",
    "SHADOWS",
    "COMPASS",
    "ENIGMAS",
    "ABSCISSA",
    "IQLUSION",
    "ILLUSION",
    "LAYERTWO",
    "CIAHEADQ",
    "INVISIBLE",
    "VIRTUALLY",
    "NORTHEAST",
    "PALIMPSEST",
    "DESPARATLY",
    "BERLINCLOCK",
    "UNDERGRUUND",
    "UNDERGROUND",
    "WELTZEITUHR",
    "TUTANKHAMEN",
    "CLOCKBERLIN",
    "EASTNORTHEAST",
    "INTERPRETATIU",
    "MENGENLEHREUHR",
]

KRYPTOS_KEYWORDS_SHORT: list[str] = [
    "EAST",
    "WEST",
    "LUCID",
    "CLOCK",
    "NORTH",
    "SHADOW",
    "MEMORY",
    "BERLIN",
    "ENIGMA",
    "CIPHER",
]


# =============================================================================
# Family A: Amsco Transposition
# =============================================================================

def amsco_enc_perm(
    col_order: list[int],
    start_size: int = 1,
    checkerboard: bool = True,
    length: int = N,
) -> list[int]:
    """Amsco transposition forward permutation: C[j] = P[enc_perm[j]].

    Fills alternating 1-char and 2-char cells row by row across w columns,
    then reads out columns in `col_order` top-to-bottom.
    For odd w, checkerboard and sequential alternation are identical.
    For even w, checkerboard (standard ACA) alternates row start sizes so
    every column contains both 1-char and 2-char cells.
    """
    w = len(col_order)
    cols: list[list[int]] = [[] for _ in range(w)]
    pos = 0
    r = 0
    seq_toggle = 0 if start_size == 1 else 1
    while pos < length:
        for c in range(w):
            if pos >= length:
                break
            if checkerboard:
                cap = 1 if ((r + c + (0 if start_size == 1 else 1)) % 2 == 0) else 2
            else:
                cap = 1 if (seq_toggle == 0) else 2
                seq_toggle ^= 1
            take = min(cap, length - pos)
            for k in range(take):
                cols[c].append(pos + k)
            pos += take
        r += 1

    enc: list[int] = []
    for c in col_order:
        enc.extend(cols[c])
    return enc


def gen_amsco() -> Iterable[tuple[str, list[int]]]:
    # 1. Exhaustive w! for w = 3..7 (3!+4!+5!+6!+7! = 5,910 column orders)
    for w in range(3, 8):
        alt_modes = (True, False) if (w % 2 == 0) else (True,)
        for perm in permutations(range(w)):
            col_order = list(perm)
            pstr = "".join(str(x) for x in col_order)
            for start_size in (1, 2):
                for chk in alt_modes:
                    mtag = "chk" if chk else "seq"
                    enc = amsco_enc_perm(col_order, start_size=start_size, checkerboard=chk)
                    yield f"amsco_w{w}({pstr},s{start_size},{mtag},fwd)", invert_perm(enc)
                    yield f"amsco_w{w}({pstr},s{start_size},{mtag},inv)", enc

    # 2. Kryptos keywords for w = 7..14 (w=7 deduped automatically; w=8..14 adds new orders)
    for kw in KRYPTOS_KEYWORDS_7_14:
        w = len(kw)
        alt_modes = (True, False) if (w % 2 == 0) else (True,)
        for aname, alpha in ALPHABETS.items():
            col_order = keyword_to_col_order(kw, alpha)
            for rev_tag, order in (("", col_order), ("_rev", list(reversed(col_order)))):
                for start_size in (1, 2):
                    for chk in alt_modes:
                        mtag = "chk" if chk else "seq"
                        enc = amsco_enc_perm(order, start_size=start_size, checkerboard=chk)
                        yield (
                            f"amsco_kw({kw},{aname}{rev_tag},s{start_size},{mtag},fwd)",
                            invert_perm(enc),
                        )
                        yield (
                            f"amsco_kw({kw},{aname}{rev_tag},s{start_size},{mtag},inv)",
                            enc,
                        )


# =============================================================================
# Family B: Swagman Transposition (Latin Square Row/Column Shifts)
# =============================================================================

def verify_latin_square(sq: list[list[int]]) -> None:
    n = len(sq)
    target = set(range(n))
    for r in range(n):
        if len(sq[r]) != n or set(sq[r]) != target:
            raise ValueError(f"Invalid Latin square row {r}: {sq[r]}")
    for c in range(n):
        if {sq[r][c] for r in range(n)} != target:
            raise ValueError(f"Invalid Latin square col {c}")


def swagman_enc_perm(
    latin_sq: list[list[int]],
    variant: str = "horiz_col",
    length: int = N,
) -> list[int]:
    """Swagman transposition forward permutation: C[j] = P[enc_perm[j]].

    Variants:
      - 'horiz_col': Standard ACA Swagman. Write plaintext horizontally into n rows
        of width ceil(length/n); permute each column c by mapping row r -> L[r][c % n];
        read out column by column (skipping empty cells).
      - 'horiz_row': Same horizontal fill & column-wise Latin permutation, read out
        row by row.
      - 'vert_col': Write plaintext row-by-row into n columns; permute each row r
        by mapping col c -> L[r % n][c]; read out column by column.
    """
    n = len(latin_sq)
    if variant in ("horiz_col", "horiz_row"):
        cols = (length + n - 1) // n
        # Fill n rows left-to-right; row r gets length cols (last row may be shorter)
        grid = [[-1] * cols for _ in range(n)]
        pos = 0
        for r in range(n):
            for c in range(cols):
                if pos < length:
                    grid[r][c] = pos
                    pos += 1
        # Permute each column c according to latin_sq[:, c % n]
        out_grid = [[-1] * cols for _ in range(n)]
        for c in range(cols):
            lc = c % n
            for r in range(n):
                if grid[r][c] != -1:
                    target_r = latin_sq[r][lc]
                    out_grid[target_r][c] = grid[r][c]
        enc: list[int] = []
        if variant == "horiz_col":
            for c in range(cols):
                for r in range(n):
                    if out_grid[r][c] != -1:
                        enc.append(out_grid[r][c])
        else:
            for r in range(n):
                for c in range(cols):
                    if out_grid[r][c] != -1:
                        enc.append(out_grid[r][c])
        return enc

    if variant == "vert_col":
        rows = (length + n - 1) // n
        out_grid = [[-1] * n for _ in range(rows)]
        for idx in range(length):
            r, c = divmod(idx, n)
            target_c = latin_sq[r % n][c]
            out_grid[r][target_c] = idx
        enc = []
        for c in range(n):
            for r in range(rows):
                if out_grid[r][c] != -1:
                    enc.append(out_grid[r][c])
        return enc

    raise ValueError(f"Unknown Swagman variant: {variant}")


def all_latin_squares(n: int) -> list[list[list[int]]]:
    """Generate all Latin squares of small order n (n <= 4)."""
    # Reduced Latin squares + all row/col/symbol permutations would duplicate;
    # direct backtracking for n=3 (12) and n=4 (576) is instantaneous.
    squares: list[list[list[int]]] = []
    grid = [[-1] * n for _ in range(n)]
    row_used = [0] * n
    col_used = [0] * n

    def _bt(cell: int) -> None:
        if cell == n * n:
            squares.append([row[:] for row in grid])
            return
        r, c = divmod(cell, n)
        used = row_used[r] | col_used[c]
        for v in range(n):
            bit = 1 << v
            if not (used & bit):
                grid[r][c] = v
                row_used[r] |= bit
                col_used[c] |= bit
                _bt(cell + 1)
                row_used[r] ^= bit
                col_used[c] ^= bit

    _bt(0)
    return squares


def random_latin_square(n: int, rng: random.Random) -> list[list[int]]:
    """Generate a randomized Latin square of order n via row/col/symbol shuffles + isotopy."""
    # Start from cyclic square and shuffle rows, cols, symbols, plus 2x2 intercalate swaps
    rperm = list(range(n))
    cperm = list(range(n))
    sperm = list(range(n))
    rng.shuffle(rperm)
    rng.shuffle(cperm)
    rng.shuffle(sperm)
    sq = [[sperm[(rperm[r] + cperm[c]) % n] for c in range(n)] for r in range(n)]
    return sq


def keyword_latin_squares(kw: str) -> list[tuple[str, list[list[int]]]]:
    """Construct 4 distinct Latin squares of order len(kw) from a keyword."""
    w = len(kw)
    p_std = keyword_to_col_order(kw, STD_ALPHABET)
    p_kry = keyword_to_col_order(kw, KRYPTOS_ALPHABET)
    out: list[tuple[str, list[list[int]]]] = [
        ("cyc", [[p_std[(r + c) % w] for c in range(w)] for r in range(w)]),
        ("acyc", [[p_std[(c - r) % w] for c in range(w)] for r in range(w)]),
        ("sum", [[(p_std[r] + p_std[c]) % w for c in range(w)] for r in range(w)]),
        ("dbl", [[(p_std[r] + p_kry[c]) % w for c in range(w)] for r in range(w)]),
    ]
    return out


def gen_swagman() -> Iterable[tuple[str, list[int]]]:
    variants = ("horiz_col", "horiz_row", "vert_col")

    # 1. Exhaustive Latin squares for n = 3 (12) and n = 4 (576)
    for n in (3, 4):
        squares = all_latin_squares(n)
        for idx, sq in enumerate(squares):
            for var in variants:
                enc = swagman_enc_perm(sq, variant=var)
                yield f"swag_n{n}({idx},{var},fwd)", invert_perm(enc)
                yield f"swag_n{n}({idx},{var},inv)", enc

    # 2. Structured + random Latin squares for n = 5, 6, 7
    rng = random.Random(3302)
    for n in (5, 6, 7):
        squares: list[tuple[str, list[list[int]]]] = [
            ("cyc", [[(r + c) % n for c in range(n)] for r in range(n)]),
            ("acyc", [[(c - r) % n for c in range(n)] for r in range(n)]),
        ]
        for i in range(98):
            squares.append((f"rand{i}", random_latin_square(n, rng)))
        for label, sq in squares:
            for var in variants:
                enc = swagman_enc_perm(sq, variant=var)
                yield f"swag_n{n}({label},{var},fwd)", invert_perm(enc)
                yield f"swag_n{n}({label},{var},inv)", enc

    # 3. Kryptos keyword Latin squares (w = 4..14)
    for kw in KRYPTOS_KEYWORDS_SHORT + KRYPTOS_KEYWORDS_7_14:
        for ktag, sq in keyword_latin_squares(kw):
            for var in variants:
                enc = swagman_enc_perm(sq, variant=var)
                yield f"swag_kw({kw},{ktag},{var},fwd)", invert_perm(enc)
                yield f"swag_kw({kw},{ktag},{var},inv)", enc


# =============================================================================
# Family C: Incomplete Width w = 2..31 Rectangular Routes (NO padding)
# =============================================================================

def _spiral_coords(h: int, w: int, clockwise: bool, start_corner: int) -> list[tuple[int, int]]:
    """Generate inward spiral coordinates for an h x w rectangle.

    start_corner: 0=TL, 1=TR, 2=BR, 3=BL.
    """
    # Directions: 0=Right, 1=Down, 2=Left, 3=Up
    dr = (0, 1, 0, -1)
    dc = (1, 0, -1, 0)
    if clockwise:
        start_pos = [(0, 0), (0, w - 1), (h - 1, w - 1), (h - 1, 0)][start_corner]
        d = start_corner  # TL->R(0), TR->D(1), BR->L(2), BL->U(3)
        turn = 1
    else:
        start_pos = [(0, 0), (0, w - 1), (h - 1, w - 1), (h - 1, 0)][start_corner]
        d = [1, 2, 3, 0][start_corner]  # TL->D(1), TR->L(2), BR->U(3), BL->R(0)
        turn = -1

    visited = [[False] * w for _ in range(h)]
    r, c = start_pos
    coords: list[tuple[int, int]] = []
    for _ in range(h * w):
        coords.append((r, c))
        visited[r][c] = True
        nr, nc = r + dr[d], c + dc[d]
        if not (0 <= nr < h and 0 <= nc < w and not visited[nr][nc]):
            d = (d + turn) % 4
            nr, nc = r + dr[d], c + dc[d]
        r, c = nr, nc
    return coords


def incomplete_grid_routes(w: int, length: int = N) -> list[tuple[str, list[int]]]:
    """Generate all incomplete rectangular route permutations for width w (NO padding).

    Cells (r, c) contain index r*w + c iff r*w + c < length; empty cells are skipped.
    """
    h = (length + w - 1) // w

    def _from_coords(coords: Iterable[tuple[int, int]]) -> list[int]:
        out: list[int] = []
        for r, c in coords:
            idx = r * w + c
            if idx < length:
                out.append(idx)
        return out

    routes: list[tuple[str, list[int]]] = []

    # 1. Columns (4 orientations)
    routes.append(("col_tb_lr", _from_coords((r, c) for c in range(w) for r in range(h))))
    routes.append(("col_tb_rl", _from_coords((r, c) for c in range(w - 1, -1, -1) for r in range(h))))
    routes.append(("col_bt_lr", _from_coords((r, c) for c in range(w) for r in range(h - 1, -1, -1))))
    routes.append(("col_bt_rl", _from_coords((r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1))))

    # 2. Reversed rows (3 non-identity orientations)
    routes.append(("row_rl_tb", _from_coords((r, c) for r in range(h) for c in range(w - 1, -1, -1))))
    routes.append(("row_lr_bt", _from_coords((r, c) for r in range(h - 1, -1, -1) for c in range(w))))
    routes.append(("row_rl_bt", _from_coords((r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1))))

    # 3. Boustrophedon (snake) rows (4 orientations)
    routes.append((
        "snake_row_tl",
        _from_coords(
            (r, c)
            for r in range(h)
            for c in (range(w) if r % 2 == 0 else range(w - 1, -1, -1))
        ),
    ))
    routes.append((
        "snake_row_tr",
        _from_coords(
            (r, c)
            for r in range(h)
            for c in (range(w - 1, -1, -1) if r % 2 == 0 else range(w))
        ),
    ))
    routes.append((
        "snake_row_bl",
        _from_coords(
            (r, c)
            for step, r in enumerate(range(h - 1, -1, -1))
            for c in (range(w) if step % 2 == 0 else range(w - 1, -1, -1))
        ),
    ))
    routes.append((
        "snake_row_br",
        _from_coords(
            (r, c)
            for step, r in enumerate(range(h - 1, -1, -1))
            for c in (range(w - 1, -1, -1) if step % 2 == 0 else range(w))
        ),
    ))

    # 4. Boustrophedon (snake) columns (4 orientations)
    routes.append((
        "snake_col_tl",
        _from_coords(
            (r, c)
            for c in range(w)
            for r in (range(h) if c % 2 == 0 else range(h - 1, -1, -1))
        ),
    ))
    routes.append((
        "snake_col_bl",
        _from_coords(
            (r, c)
            for c in range(w)
            for r in (range(h - 1, -1, -1) if c % 2 == 0 else range(h))
        ),
    ))
    routes.append((
        "snake_col_tr",
        _from_coords(
            (r, c)
            for step, c in enumerate(range(w - 1, -1, -1))
            for r in (range(h) if step % 2 == 0 else range(h - 1, -1, -1))
        ),
    ))
    routes.append((
        "snake_col_br",
        _from_coords(
            (r, c)
            for step, c in enumerate(range(w - 1, -1, -1))
            for r in (range(h - 1, -1, -1) if step % 2 == 0 else range(h))
        ),
    ))

    # 5. Anti-diagonals (r + c = d) and Main diagonals (r - c = d)
    anti_diags: list[list[tuple[int, int]]] = []
    for d in range(h + w - 1):
        r_lo = max(0, d - (w - 1))
        r_hi = min(h - 1, d)
        anti_diags.append([(r, d - r) for r in range(r_lo, r_hi + 1)])

    routes.append(("adiag_dl_fwd", _from_coords(pt for diag in anti_diags for pt in diag)))
    routes.append(("adiag_ur_fwd", _from_coords(pt for diag in anti_diags for pt in reversed(diag))))
    routes.append(("adiag_dl_rev", _from_coords(pt for diag in reversed(anti_diags) for pt in diag)))
    routes.append((
        "adiag_snake",
        _from_coords(
            pt
            for i, diag in enumerate(anti_diags)
            for pt in (diag if i % 2 == 0 else reversed(diag))
        ),
    ))

    main_diags: list[list[tuple[int, int]]] = []
    for d in range(-(w - 1), h):
        r_lo = max(0, d)
        r_hi = min(h - 1, d + w - 1)
        main_diags.append([(r, r - d) for r in range(r_lo, r_hi + 1)])

    routes.append(("mdiag_dr_fwd", _from_coords(pt for diag in main_diags for pt in diag)))
    routes.append(("mdiag_ul_fwd", _from_coords(pt for diag in main_diags for pt in reversed(diag))))
    routes.append(("mdiag_dr_rev", _from_coords(pt for diag in reversed(main_diags) for pt in diag)))
    routes.append((
        "mdiag_snake",
        _from_coords(
            pt
            for i, diag in enumerate(main_diags)
            for pt in (diag if i % 2 == 0 else reversed(diag))
        ),
    ))

    # 6. Spirals CW & CCW from all 4 corners (inward & outward)
    corners = ("tl", "tr", "br", "bl")
    for c_idx, cname in enumerate(corners):
        for cw, cw_tag in ((True, "cw"), (False, "ccw")):
            sp = _spiral_coords(h, w, clockwise=cw, start_corner=c_idx)
            routes.append((f"spiral_{cw_tag}_in_{cname}", _from_coords(sp)))
            routes.append((f"spiral_{cw_tag}_out_{cname}", _from_coords(reversed(sp))))

    return routes


def gen_incomplete_routes() -> Iterable[tuple[str, list[int]]]:
    for w in range(2, 32):
        for rname, enc in incomplete_grid_routes(w):
            yield f"route_w{w}({rname},fwd)", invert_perm(enc)
            yield f"route_w{w}({rname},inv)", enc


# =============================================================================
# Family D: Fleissner Turning Grille Simulated Annealing
# =============================================================================

def _rotate_cw(r: int, c: int, m: int, steps: int) -> tuple[int, int]:
    for _ in range(steps % 4):
        r, c = c, m - 1 - r
    return r, c


# Precompute 25 orbits of 10x10 and 12 orbits of 7x7 (each orbit has 4 cell indices)
ORBITS_10X10: list[tuple[int, int, int, int]] = []
for _r in range(5):
    for _c in range(5):
        ORBITS_10X10.append(
            tuple(
                _rotate_cw(_r, _c, 10, s)[0] * 10 + _rotate_cw(_r, _c, 10, s)[1]
                for s in range(4)
            )
        )

ORBITS_7X7: list[tuple[int, int, int, int]] = []
for _r in range(3):
    for _c in range(4):
        ORBITS_7X7.append(
            tuple(
                _rotate_cw(_r, _c, 7, s)[0] * 7 + _rotate_cw(_r, _c, 7, s)[1]
                for s in range(4)
            )
        )


def fleissner_10x10_enc_perm(
    choices: list[int], ccw: bool = False, pad_start: bool = False
) -> list[int]:
    """Fast 10x10 Fleissner turning grille forward perm (25 orbits, 3 nulls -> 97 chars)."""
    rot_seq = (0, 3, 2, 1) if ccw else (0, 1, 2, 3)
    pos_seq: list[int] = []
    for rot in rot_seq:
        cells = [ORBITS_10X10[k][(choices[k] + rot) & 3] for k in range(25)]
        cells.sort()
        pos_seq.extend(cells)

    grid = [-1] * 100
    active = pos_seq[3:] if pad_start else pos_seq[:97]
    for pt_idx, cell in enumerate(active):
        grid[cell] = pt_idx
    return [v for v in grid if v != -1]


def fleissner_7x7x2_enc_perm(
    choices1: list[int],
    choices2: list[int],
    ccw: bool = False,
    center_first: bool = False,
) -> list[int]:
    """Fast 7x7 x 2 Fleissner turning grille forward perm (49 + 48 = 97 chars, 1 null)."""
    rot_seq = (0, 3, 2, 1) if ccw else (0, 1, 2, 3)

    def _block(choices: list[int], include_center: bool) -> list[int]:
        seq: list[int] = []
        if include_center and center_first:
            seq.append(24)  # (3, 3)
        for rot in rot_seq:
            cells = [ORBITS_7X7[k][(choices[k] + rot) & 3] for k in range(12)]
            cells.sort()
            seq.extend(cells)
        if include_center and not center_first:
            seq.append(24)
        grid = [-1] * 49
        for pt_idx, cell in enumerate(seq):
            grid[cell] = pt_idx
        return [v for v in grid if v != -1]

    b1 = _block(choices1, include_center=True)
    b2 = _block(choices2, include_center=False)
    return b1 + [v + 49 for v in b2]


# Fast scalar evaluators for SA inner loop
_CT_STD_LIST = CT_INT["STD"].tolist()
_CT_KRY_LIST = CT_INT["KRYPTOS"].tolist()
_PT_STD_LIST = PT_CRIB_INT["STD"].tolist()
_PT_KRY_LIST = PT_CRIB_INT["KRYPTOS"].tolist()


def _fast_periodic_ioc(sigma: list[int], period: int) -> float:
    """Fast periodic IoC of M[i] = C[sigma[i]] for a given period."""
    ct = _CT_STD_LIST
    if period == 1:
        counts = [0] * 26
        for idx in sigma:
            counts[ct[idx]] += 1
        num = 0
        for c in counts:
            num += c * (c - 1)
        return num / (N * (N - 1))

    total_ioc = 0.0
    for r in range(period):
        counts = [0] * 26
        length = 0
        for i in range(r, N, period):
            counts[ct[sigma[i]]] += 1
            length += 1
        num = 0
        for c in counts:
            if c > 1:
                num += c * (c - 1)
        total_ioc += num / (length * (length - 1))
    return total_ioc / period


def _fast_crib_score(
    sigma: list[int],
    period: int,
    order_st: bool,
    ct_list: list[int],
    pt_list: list[int],
    beaufort: bool,
) -> int:
    """Fast crib match count for a single (period, order, alphabet, mode)."""
    if order_st:
        groups = SUB_TRANS_GROUPS_PY[period]
        total = 0
        for g in groups:
            lg = len(g)
            if lg == 1:
                total += 1
            elif lg == 2:
                i0, i1 = g[0], g[1]
                c0, p0 = ct_list[sigma[CRIB_POS_LIST[i0]]], pt_list[i0]
                c1, p1 = ct_list[sigma[CRIB_POS_LIST[i1]]], pt_list[i1]
                k0 = (c0 + p0) % 26 if beaufort else (c0 - p0) % 26
                k1 = (c1 + p1) % 26 if beaufort else (c1 - p1) % 26
                total += 2 if k0 == k1 else 1
            else:
                counts: dict[int, int] = {}
                best = 0
                for idx in g:
                    c = ct_list[sigma[CRIB_POS_LIST[idx]]]
                    p = pt_list[idx]
                    k = (c + p) % 26 if beaufort else (c - p) % 26
                    nv = counts.get(k, 0) + 1
                    counts[k] = nv
                    if nv > best:
                        best = nv
                total += best
        return total

    # Trans -> Sub
    buckets: list[dict[int, int]] = [{} for _ in range(period)]
    for idx in range(NUM_CRIBS):
        s_pos = sigma[CRIB_POS_LIST[idx]]
        c = ct_list[s_pos]
        p = pt_list[idx]
        k = (c + p) % 26 if beaufort else (c - p) % 26
        b = buckets[s_pos % period]
        b[k] = b.get(k, 0) + 1
    total = 0
    for b in buckets:
        if b:
            total += max(b.values())
    return total


def run_fleissner_sa(tracker: Tracker) -> tuple[int, dict[str, float]]:
    """Run Simulated Annealing over 10x10 (25 orbits) and 7x7 x 2 (24/12 orbits)."""
    rng = random.Random(3304)
    family = "D_fleissner_sa"
    sa_evals = 0
    candidates_to_full_eval: list[tuple[str, list[int]]] = []
    best_sa_pioc_by_mode: dict[str, float] = {}

    def _run_one_sa(
        grille_type: str,
        direction: str,
        objective: str,
        period: int,
        order_st: bool,
        aname: str,
        beaufort: bool,
        steps: int,
    ) -> None:
        nonlocal sa_evals
        ct_list = _CT_STD_LIST if aname == "STD" else _CT_KRY_LIST
        pt_list = _PT_STD_LIST if aname == "STD" else _PT_KRY_LIST
        n_vars = 25 if grille_type == "10x10" else (24 if grille_type == "7x7x2_ind" else 12)
        state = [rng.randrange(4) for _ in range(n_vars)]

        def _make_sigma(st: list[int]) -> list[int]:
            if grille_type == "10x10":
                enc = fleissner_10x10_enc_perm(st, ccw=False, pad_start=False)
            elif grille_type == "7x7x2_ind":
                enc = fleissner_7x7x2_enc_perm(st[:12], st[12:], ccw=False, center_first=False)
            else:
                enc = fleissner_7x7x2_enc_perm(st, st, ccw=False, center_first=False)
            return invert_perm(enc) if direction == "fwd" else enc

        def _score(sigma: list[int]) -> tuple[float, int, float]:
            pioc = _fast_periodic_ioc(sigma, period)
            if objective == "pioc":
                return pioc * 100.0, 0, pioc
            crib_m = _fast_crib_score(sigma, period, order_st, ct_list, pt_list, beaufort)
            # Combine crib consistency + periodic IoC (0.01 IoC ~ 0.5 crib match)
            return crib_m + 50.0 * pioc, crib_m, pioc

        cur_sigma = _make_sigma(state)
        cur_sc, cur_m, cur_pioc = _score(cur_sigma)
        sa_evals += 1

        best_sc = cur_sc
        best_sigma = cur_sigma
        best_pioc = cur_pioc
        best_m = cur_m

        t_start = 1.5 if objective != "pioc" else 0.6
        t_end = 0.03
        decay = (t_end / t_start) ** (1.0 / max(1, steps))
        temp = t_start

        for _ in range(steps):
            k = rng.randrange(n_vars)
            old_v = state[k]
            new_v = (old_v + 1 + rng.randrange(3)) & 3
            state[k] = new_v

            cand_sigma = _make_sigma(state)
            cand_sc, cand_m, cand_pioc = _score(cand_sigma)
            sa_evals += 1

            delta = cand_sc - cur_sc
            if delta >= 0.0 or rng.random() < math.exp(delta / temp):
                cur_sigma = cand_sigma
                cur_sc = cand_sc
                cur_m = cand_m
                cur_pioc = cand_pioc
                if cand_sc > best_sc:
                    best_sc = cand_sc
                    best_sigma = cand_sigma
                    best_pioc = cand_pioc
                    best_m = cand_m
            else:
                state[k] = old_v
            temp *= decay

        mtag = "beau" if beaufort else "vig"
        otag = "ST" if order_st else "TS"
        desc = (
            f"fleiss_sa_{grille_type}({direction},{objective},p{period},"
            f"{otag},{aname},{mtag},m={best_m},pioc={best_pioc:.4f})"
        )
        candidates_to_full_eval.append((desc, best_sigma))
        prev = best_sa_pioc_by_mode.get(grille_type, 0.0)
        if best_pioc > prev:
            best_sa_pioc_by_mode[grille_type] = best_pioc

    # Schedule of SA restarts covering 10x10, 7x7x2 independent, and 7x7x2 shared
    # across p = 1..12, both crib+pioc and pure pioc objectives, fwd & inv
    configs: list[tuple[str, str, str, int, bool, str, bool, int]] = []

    # 1. Crib + Periodic IoC SA for p = 3..12 (10x10 and 7x7x2_ind and 7x7x2_shr)
    for gtype in ("10x10", "7x7x2_ind", "7x7x2_shr"):
        for p in range(3, 13):
            for direction in ("fwd", "inv"):
                order_st = (p % 2 == 0) if direction == "fwd" else (p % 2 == 1)
                aname = "KRYPTOS" if (p % 2 == 1) else "STD"
                beaufort = (p % 3 == 0)
                configs.append((gtype, direction, "crib+pioc", p, order_st, aname, beaufort, 1800))

    # 2. Pure Periodic IoC SA (crib-free, prevents crib overfitting) for p = 1..12
    for gtype in ("10x10", "7x7x2_ind", "7x7x2_shr"):
        for p in range(1, 13):
            for direction in ("fwd", "inv"):
                configs.append((gtype, direction, "pioc", p, True, "STD", False, 1400))

    for cfg in configs:
        _run_one_sa(*cfg)

    # Full p=1..15 x STD/KRYPTOS x Vig/Beau/Var x ST/TS evaluation on all SA optima
    evaluate_stream(family, candidates_to_full_eval, tracker, batch_size=64, dedup=True)
    return sa_evals, best_sa_pioc_by_mode


# =============================================================================
# Synthetic Roundtrip & Scoring Verification
# =============================================================================

def run_synthetic_tests() -> None:
    """Verify exact roundtrip encryption/decryption and 24/24 crib recovery for all 4 families."""
    rng = random.Random(12345)
    # Build a synthetic 97-char plaintext containing the official K4 cribs
    pt_chars = [STD_ALPHABET[rng.randrange(26)] for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)

    def _apply_perm(text: str, perm: list[int]) -> str:
        return "".join(text[i] for i in perm)

    def _sub_encrypt(text: str, key: str, alpha: str, mode: str) -> str:
        idx = {c: i for i, c in enumerate(alpha)}
        kv = [idx[c] for c in key]
        p = len(kv)
        out = []
        for i, ch in enumerate(text):
            pv = idx[ch]
            k = kv[i % p]
            if mode == "vigenere":
                cv = (pv + k) % 26
            elif mode == "beaufort":
                cv = (k - pv) % 26
            elif mode == "variant":
                cv = (pv - k) % 26
            else:
                raise ValueError(mode)
            out.append(alpha[cv])
        return "".join(out)

    # 1. Pure transposition roundtrips for all 4 families
    amsco_p = amsco_enc_perm(keyword_to_col_order("KRYPTOS"), start_size=2, checkerboard=True)
    verify_perm(amsco_p)
    assert _apply_perm(_apply_perm(synth_pt, amsco_p), invert_perm(amsco_p)) == synth_pt

    amsco_even = amsco_enc_perm([2, 0, 3, 1], start_size=1, checkerboard=False)
    verify_perm(amsco_even)
    assert _apply_perm(_apply_perm(synth_pt, amsco_even), invert_perm(amsco_even)) == synth_pt

    kw_sq = keyword_latin_squares("KRYPTOS")[0][1]
    verify_latin_square(kw_sq)
    for var in ("horiz_col", "horiz_row", "vert_col"):
        sw_p = swagman_enc_perm(kw_sq, variant=var)
        verify_perm(sw_p)
        assert _apply_perm(_apply_perm(synth_pt, sw_p), invert_perm(sw_p)) == synth_pt

    for w in (2, 7, 14, 31):
        for rname, r_p in incomplete_grid_routes(w):
            verify_perm(r_p)
            assert _apply_perm(_apply_perm(synth_pt, r_p), invert_perm(r_p)) == synth_pt, (
                f"Route roundtrip failed: w={w} {rname}"
            )

    f10_p = fleissner_10x10_enc_perm([i % 4 for i in range(25)])
    verify_perm(f10_p)
    assert _apply_perm(_apply_perm(synth_pt, f10_p), invert_perm(f10_p)) == synth_pt

    f72_p = fleissner_7x7x2_enc_perm([i % 4 for i in range(12)], [(i + 1) % 4 for i in range(12)])
    verify_perm(f72_p)
    assert _apply_perm(_apply_perm(synth_pt, f72_p), invert_perm(f72_p)) == synth_pt

    # 2. Combined Sub->Trans and Trans->Sub roundtrips + exact 24/24 scorer check
    test_cases = [
        ("Amsco+Sub->Trans", amsco_p, "Sub->Trans", "KRYPTOS", "vigenere", "PALIMPSEST"),
        ("Swagman+Trans->Sub", swagman_enc_perm(kw_sq, "horiz_col"), "Trans->Sub", "STD", "beaufort", "CLOCK"),
        ("Route+Sub->Trans", incomplete_grid_routes(11)[16][1], "Sub->Trans", "STD", "variant", "BERLIN"),
        ("Fleissner+Trans->Sub", f10_p, "Trans->Sub", "KRYPTOS", "vigenere", "SHADOW"),
    ]
    for label, enc_p, order, aname, mode, key in test_cases:
        alpha = ALPHABETS[aname]
        if order == "Sub->Trans":
            mid = _sub_encrypt(synth_pt, key, alpha, mode)
            synth_ct = _apply_perm(mid, enc_p)
        else:
            mid = _apply_perm(synth_pt, enc_p)
            synth_ct = _sub_encrypt(mid, key, alpha, mode)

        # Build CT_INT map for synthetic ciphertext and evaluate
        synth_ct_int = {
            a: np.array([{ch: i for i, ch in enumerate(ALPHABETS[a])}[c] for c in synth_ct], dtype=np.int16)
            for a in ALPHABETS
        }
        tr = Tracker()
        evaluate_batch("synth", [label], [invert_perm(enc_p)], tr, ct_int_map=synth_ct_int, check_pioc=False)
        assert tr.best_overall is not None and tr.best_overall.matches == 24, (
            f"Synthetic 24/24 recovery failed for {label}: got {tr.best_overall}"
        )
        # Verify full plaintext recovery for matching mode/period
        rec_key, rec_pt = decrypt_candidate(
            Hit(
                family="synth",
                desc=label,
                order=order,
                alphabet=aname,
                mode="beaufort" if mode == "beaufort" else "vigenere/variant",
                period=len(key),
                matches=24,
                occupied_residues=len(key),
                excess=24 - len(key),
                sigma=invert_perm(enc_p),
            ),
            ct=synth_ct,
        )
        matched, total = check_cribs(rec_pt)
        assert matched == total == 24, f"Decrypt crib check failed for {label}: {matched}/{total}"
        assert rec_pt == synth_pt, f"Exact plaintext recovery failed for {label}"


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H33: Irregular & Non-Columnar Transpositions x Polyalphabetic Sub")
    print("=" * 78)

    run_synthetic_tests()
    print("[OK] All synthetic roundtrip & 24/24 crib-recovery assertions passed.\n")

    tracker = Tracker()

    # Family A: Amsco
    ta = time.perf_counter()
    evaluate_stream("A_amsco", gen_amsco(), tracker)
    print(
        f"[A] Amsco done: {tracker.family_perms.get('A_amsco', 0):,} unique perms, "
        f"{tracker.family_configs.get('A_amsco', 0):,} configs ({time.perf_counter() - ta:.2f}s)"
    )

    # Family B: Swagman
    tb = time.perf_counter()
    evaluate_stream("B_swagman", gen_swagman(), tracker)
    print(
        f"[B] Swagman done: {tracker.family_perms.get('B_swagman', 0):,} unique perms, "
        f"{tracker.family_configs.get('B_swagman', 0):,} configs ({time.perf_counter() - tb:.2f}s)"
    )

    # Family C: Incomplete Width 2..31 Routes
    tc = time.perf_counter()
    evaluate_stream("C_incomplete_routes", gen_incomplete_routes(), tracker)
    print(
        f"[C] Incomplete Routes (w=2..31) done: "
        f"{tracker.family_perms.get('C_incomplete_routes', 0):,} unique perms, "
        f"{tracker.family_configs.get('C_incomplete_routes', 0):,} configs ({time.perf_counter() - tc:.2f}s)"
    )

    # Family D: Fleissner SA
    td = time.perf_counter()
    sa_evals, sa_piocs = run_fleissner_sa(tracker)
    print(
        f"[D] Fleissner SA done: {sa_evals:,} SA evaluations -> "
        f"{tracker.family_perms.get('D_fleissner_sa', 0):,} optima fully scored, "
        f"{tracker.family_configs.get('D_fleissner_sa', 0):,} configs ({time.perf_counter() - td:.2f}s)"
    )

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print("SUMMARY BY FAMILY")
    print("=" * 78)
    for fam in ("A_amsco", "B_swagman", "C_incomplete_routes", "D_fleissner_sa"):
        b_hit = tracker.family_best.get(fam)
        b_ex = tracker.family_best_excess.get(fam)
        b_pure = tracker.family_best_pure.get(fam)
        pioc_val, pioc_p, pioc_desc = tracker.family_best_pioc.get(fam, (0.0, 0, "-"))
        print(f"\n--- {fam} ---")
        print(
            f"  Unique perms: {tracker.family_perms.get(fam, 0):,} | "
            f"Configs: {tracker.family_configs.get(fam, 0):,}"
        )
        if b_pure:
            print(f"  Best Pure: {b_pure.matches}/24  ({b_pure.desc})")
        if b_hit:
            _, pt = decrypt_candidate(b_hit)
            print(
                f"  Best Matches: {b_hit.matches}/24 (excess +{b_hit.excess}, occ={b_hit.occupied_residues}, "
                f"p={b_hit.period}, {b_hit.order}, {b_hit.alphabet}, {b_hit.mode}) "
                f"| IoC={index_of_coincidence(pt):.4f} | {b_hit.desc}"
            )
        if b_ex:
            _, pt_ex = decrypt_candidate(b_ex)
            print(
                f"  Best Excess:  +{b_ex.excess} ({b_ex.matches}/24, occ={b_ex.occupied_residues}, "
                f"p={b_ex.period}, {b_ex.order}, {b_ex.alphabet}, {b_ex.mode}) "
                f"| IoC={index_of_coincidence(pt_ex):.4f} | {b_ex.desc}"
            )
        print(f"  Best Periodic IoC (p=2..15): {pioc_val:.4f} at p={pioc_p} ({pioc_desc})")

    print("\n" + "=" * 78)
    print("OVERALL RESULTS")
    print("=" * 78)
    total_tested = tracker.total_configs + sa_evals
    print(f"Total unique perms (batch evaluated): {tracker.total_perms:,}")
    print(f"Total cipher configs evaluated:       {tracker.total_configs:,}")
    print(f"Total Fleissner SA evaluations:       {sa_evals:,}")
    print(f"Combined evaluations:                 {total_tested:,}")
    print(f"Perfect 24/24 crib hits:              {len(tracker.perfect_hits)}")
    print(f"Baseline K4 IoC:                      {index_of_coincidence(K4_CIPHERTEXT):.4f}")

    if tracker.best_overall:
        h = tracker.best_overall
        kstr, pt = decrypt_candidate(h)
        print(
            f"\nBest Overall Crib Match: {h.matches}/24 (excess +{h.excess}, p={h.period}, "
            f"{h.order}, {h.alphabet}, {h.mode})"
        )
        print(f"  Family/Desc: {h.family} | {h.desc}")
        print(f"  Key:         {kstr}")
        print(f"  PT IoC:      {index_of_coincidence(pt):.4f}")
        print(f"  PT sample:   {pt}")

    if tracker.best_excess:
        h = tracker.best_excess
        kstr, pt = decrypt_candidate(h)
        print(
            f"\nBest Overall Excess: +{h.excess} ({h.matches}/24, occ={h.occupied_residues}, "
            f"p={h.period}, {h.order}, {h.alphabet}, {h.mode})"
        )
        print(f"  Family/Desc: {h.family} | {h.desc}")
        print(f"  Key:         {kstr}")
        print(f"  PT IoC:      {index_of_coincidence(pt):.4f}")
        print(f"  PT sample:   {pt}")

    if tracker.perfect_hits:
        print("\n[!] PERFECT 24/24 HITS:")
        for ph in tracker.perfect_hits[:10]:
            kstr, pt = decrypt_candidate(ph)
            print(
                f"  {ph.family} | {ph.desc} | p={ph.period} {ph.order} {ph.alphabet} {ph.mode} "
                f"| key={kstr} | IoC={index_of_coincidence(pt):.4f} | PT={pt}"
            )

    print(f"\nElapsed time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
