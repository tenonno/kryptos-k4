"""Experiment H17: International Manual Transposition Hybrids for Kryptos K4.

Tests 4 famous Cold War / European manual transposition families combined with
periodic polyalphabetic substitution (STD / KRYPTOS x Vig / Beau / Var,
periods p = 1..15, both Sub->Trans and Trans->Sub, plus pure transposition
and Quagmire I/II for SOE Double Columnar):

  A. French Myszkowski Transposition (repeated-letter keywords read across tied
     columns row-by-row): 18 Kryptos-related keywords + all distinct Myszkowski
     rank patterns of widths 4..6.
  B. Soviet VIC Disrupted (Triangular/Staircase) Transposition: widths 7..14
     with standard, keyword, and sampled column orders (inclusive & exclusive
     triangle bounds).
  C. German Fleissner Turning Grille: 10x10 (100 cells, 3 nulls) and 7x7 x 2
     (98 cells, 1 null) structured & random valid 4-rotation grilles, checking
     periodic IoC & crib consistency.
  D. British SOE Double Columnar Transposition: ordered pairs of Kryptos /
     historical keywords (width 5..14) applied twice, with and without
     Vigenere / Beaufort / Quagmire I-III layers.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    index_of_coincidence,
    periodic_ioc,
    vigenere_decrypt,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)
PERIODS = tuple(range(1, 16))

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}

# Precompute integer arrays for CT and crib PT under STD and KRYPTOS
CT_INT: dict[str, np.ndarray] = {}
PT_CRIB_INT: dict[str, np.ndarray] = {}
for _aname, _alpha in ALPHABETS.items():
    _idx = {ch: i for i, ch in enumerate(_alpha)}
    CT_INT[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    PT_CRIB_INT[_aname] = np.array(
        [_idx[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16
    )

# Precompute residue groupings for Sub->Trans (coset = crib_pos % p)
SUB_TRANS_GROUPS: dict[int, list[np.ndarray]] = {}
for _p in PERIODS:
    SUB_TRANS_GROUPS[_p] = [
        np.where((CRIB_POS % _p) == _r)[0]
        for _r in range(_p)
        if np.any((CRIB_POS % _p) == _r)
    ]


@dataclass
class Hit:
    family: str
    desc: str
    order: str          # "Sub->Trans", "Trans->Sub", or "Pure"
    alphabet: str       # "STD", "KRYPTOS", "Q1(K/S)", "Q2(S/K)", or "NONE"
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


def verify_perm(perm: list[int]) -> None:
    if len(perm) != N or len(set(perm)) != N:
        raise ValueError(f"Invalid permutation of length {len(perm)}")


def keyword_to_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> list[int]:
    """Stable alphabetical column read-out order (0..w-1) for a keyword."""
    rank_map = {ch: i for i, ch in enumerate(alphabet)}
    indexed = [(rank_map[ch], i) for i, ch in enumerate(keyword)]
    indexed.sort()
    return [i for _, i in indexed]


def keyword_to_myszkowski_ranks(
    keyword: str, alphabet: str = STD_ALPHABET
) -> tuple[int, ...]:
    """Assign Myszkowski ranks (equal letters share the same rank)."""
    rank_map = {ch: i for i, ch in enumerate(alphabet)}
    unique_sorted = sorted(set(keyword), key=lambda ch: rank_map[ch])
    r_idx = {ch: i for i, ch in enumerate(unique_sorted)}
    return tuple(r_idx[ch] for ch in keyword)


def decrypt_candidate(hit: Hit) -> tuple[str, str]:
    """Reconstruct best-fit periodic key and decrypt K4 for a Hit."""
    sigma = hit.sigma
    ct = K4_CIPHERTEXT
    if hit.order == "Pure":
        pt = "".join(ct[sigma[i]] for i in range(N))
        return "-", pt

    if hit.alphabet == "Q1(K/S)":
        p_alpha, c_alpha = KRYPTOS_ALPHABET, STD_ALPHABET
    elif hit.alphabet == "Q2(S/K)":
        p_alpha, c_alpha = STD_ALPHABET, KRYPTOS_ALPHABET
    else:
        p_alpha = c_alpha = ALPHABETS[hit.alphabet]

    p_idx = {ch: i for i, ch in enumerate(p_alpha)}
    c_idx = {ch: i for i, ch in enumerate(c_alpha)}

    votes: list[list[int]] = [[0] * 26 for _ in range(hit.period)]
    for pos, p_ch in CRIB_CHARS.items():
        c_val = c_idx[ct[sigma[pos]]]
        p_val = p_idx[p_ch]
        k_val = (c_val + p_val) % 26 if hit.mode == "beaufort" else (c_val - p_val) % 26
        res = (pos % hit.period) if hit.order == "Sub->Trans" else (sigma[pos] % hit.period)
        votes[res][k_val] += 1

    key_vals = [int(np.argmax(v)) for v in votes]
    key_str = "".join(p_alpha[k] for k in key_vals)

    def _dec(text: str) -> str:
        out = []
        for i, ch in enumerate(text):
            cv = c_idx[ch]
            kv = key_vals[i % hit.period]
            pv = (kv - cv) % 26 if hit.mode == "beaufort" else (cv - kv) % 26
            out.append(p_alpha[pv])
        return "".join(out)

    if hit.order == "Sub->Trans":
        m_text = "".join(ct[sigma[i]] for i in range(N))
        pt = _dec(m_text)
    else:
        m_text = _dec(ct)
        pt = "".join(m_text[sigma[i]] for i in range(N))

    return key_str, pt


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
        if hit.matches == NUM_CRIBS and len(self.perfect_hits) < 50:
            self.perfect_hits.append(hit)


def check_periodic_ioc_batch(
    family: str,
    descs: list[str],
    sigmas_arr: np.ndarray,
    tracker: Tracker,
) -> None:
    """Vectorized periodic IoC check on M[i] = C[sigma[i]] for p = 2..15."""
    B = sigmas_arr.shape[0]
    m_int = CT_INT["STD"][sigmas_arr]  # (B, 97)
    best_val, best_p, best_desc = tracker.family_best_pioc.get(family, (0.0, 0, ""))
    for p in range(2, 16):
        # Average IoC across p cosets
        coset_iocs = np.zeros(B, dtype=np.float64)
        for r in range(p):
            col = m_int[:, r::p]  # (B, L)
            L = col.shape[1]
            # Count matching pairs in coset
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
    sigmas_full: list[list[int]],
    tracker: Tracker,
    include_quagmire_12: bool = False,
    check_pioc: bool = False,
) -> None:
    B = len(sigmas_full)
    if B == 0:
        return

    alpha_pairs: list[tuple[str, str, str]] = [
        ("STD", "STD", "STD"),
        ("KRYPTOS", "KRYPTOS", "KRYPTOS"),
    ]
    if include_quagmire_12:
        alpha_pairs.append(("Q1(K/S)", "KRYPTOS", "STD"))
        alpha_pairs.append(("Q2(S/K)", "STD", "KRYPTOS"))

    # Pure + (2 orders * len(alpha_pairs) * 3 modes (vig/var/beau) * len(PERIODS))
    n_configs = B * (1 + 2 * len(alpha_pairs) * 3 * len(PERIODS))
    tracker.total_perms += B
    tracker.total_configs += n_configs
    tracker.family_perms[family] = tracker.family_perms.get(family, 0) + B
    tracker.family_configs[family] = tracker.family_configs.get(family, 0) + n_configs

    sigmas_arr = np.array(sigmas_full, dtype=np.int32)
    sigmas_crib = sigmas_arr[:, CRIB_POS]  # (B, 24)

    if check_pioc:
        check_periodic_ioc_batch(family, descs, sigmas_arr, tracker)

    # Pure transposition (no substitution)
    c_std = CT_INT["STD"][sigmas_crib]
    pure_matches = (c_std == PT_CRIB_INT["STD"]).sum(axis=1)
    p_idx = int(np.argmax(pure_matches))
    pm = int(pure_matches[p_idx])
    tracker.update(
        Hit(
            family=family,
            desc=descs[p_idx],
            order="Pure",
            alphabet="NONE",
            mode="identity",
            period=0,
            matches=pm,
            occupied_residues=0,
            excess=pm,
            sigma=sigmas_full[p_idx],
        )
    )

    for label, p_aname, c_aname in alpha_pairs:
        c_mapped = CT_INT[c_aname][sigmas_crib]
        p_crib = PT_CRIB_INT[p_aname]
        keys_vig = (c_mapped - p_crib) % 26
        keys_beau = (c_mapped + p_crib) % 26

        for mode_name, keys_batch in (
            ("vigenere/variant", keys_vig),
            ("beaufort", keys_beau),
        ):
            # Order A: Sub -> Trans
            for period in PERIODS:
                matches, occ = score_sub_then_trans_batch(keys_batch, period)
                best_idx = int(np.argmax(matches))
                best_m = int(matches[best_idx])
                tracker.update(
                    Hit(
                        family=family,
                        desc=descs[best_idx],
                        order="Sub->Trans",
                        alphabet=label,
                        mode=mode_name,
                        period=period,
                        matches=best_m,
                        occupied_residues=occ,
                        excess=best_m - occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        if int(idx) != best_idx:
                            tracker.update(
                                Hit(
                                    family=family,
                                    desc=descs[int(idx)],
                                    order="Sub->Trans",
                                    alphabet=label,
                                    mode=mode_name,
                                    period=period,
                                    matches=NUM_CRIBS,
                                    occupied_residues=occ,
                                    excess=NUM_CRIBS - occ,
                                    sigma=sigmas_full[int(idx)],
                                )
                            )

            # Order B: Trans -> Sub
            for period in PERIODS:
                matches, occ_arr = score_trans_then_sub_batch(
                    keys_batch, sigmas_crib, period
                )
                excess_arr = matches - occ_arr
                score_key = matches.astype(np.int32) * 100 + excess_arr.astype(np.int32)
                best_idx = int(np.argmax(score_key))
                best_m = int(matches[best_idx])
                best_occ = int(occ_arr[best_idx])
                tracker.update(
                    Hit(
                        family=family,
                        desc=descs[best_idx],
                        order="Trans->Sub",
                        alphabet=label,
                        mode=mode_name,
                        period=period,
                        matches=best_m,
                        occupied_residues=best_occ,
                        excess=best_m - best_occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        if int(idx) != best_idx:
                            tracker.update(
                                Hit(
                                    family=family,
                                    desc=descs[int(idx)],
                                    order="Trans->Sub",
                                    alphabet=label,
                                    mode=mode_name,
                                    period=period,
                                    matches=NUM_CRIBS,
                                    occupied_residues=int(occ_arr[int(idx)]),
                                    excess=NUM_CRIBS - int(occ_arr[int(idx)]),
                                    sigma=sigmas_full[int(idx)],
                                )
                            )


def run_in_batches(
    family: str,
    items: Iterable[tuple[str, list[int]]],
    tracker: Tracker,
    batch_size: int = 1024,
    include_quagmire_12: bool = False,
    check_pioc: bool = False,
) -> None:
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for desc, sigma in items:
        key = tuple(sigma)
        if key in seen:
            continue
        seen.add(key)
        descs.append(desc)
        sigmas.append(sigma)
        if len(sigmas) >= batch_size:
            evaluate_batch(
                family,
                descs,
                sigmas,
                tracker,
                include_quagmire_12=include_quagmire_12,
                check_pioc=check_pioc,
            )
            descs.clear()
            sigmas.clear()
    if sigmas:
        evaluate_batch(
            family,
            descs,
            sigmas,
            tracker,
            include_quagmire_12=include_quagmire_12,
            check_pioc=check_pioc,
        )


# =============================================================================
# Family A: French Myszkowski Transposition
# =============================================================================

MYSZKOWSKI_KEYWORDS = [
    "PALIMPSEST",
    "ABSCISSA",
    "KRYPTOS",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "MENGENLEHREUHR",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "TUTANKHAMEN",
    "ILLUSION",
    "IQLUSION",
    "DESPARATLY",
    "SHADOW",
    "LIGHT",
    "LAYERTWO",
    "KOMPASS",
    "LODESTONE",
]


def myszkowski_src(ranks: tuple[int, ...], length: int = N) -> list[int]:
    """Return src where C[j] = M[src[j]] for Myszkowski transposition."""
    w = len(ranks)
    num_rows = (length + w - 1) // w
    groups: dict[int, list[int]] = {}
    for c, rk in enumerate(ranks):
        groups.setdefault(rk, []).append(c)

    src: list[int] = []
    for rk in sorted(groups):
        cols = groups[rk]
        if len(cols) == 1:
            c = cols[0]
            for r in range(num_rows):
                idx = r * w + c
                if idx < length:
                    src.append(idx)
        else:
            for r in range(num_rows):
                for c in cols:
                    idx = r * w + c
                    if idx < length:
                        src.append(idx)
    return src


def iter_weak_orderings(w: int) -> Iterable[tuple[int, ...]]:
    """Yield all weak orderings (Myszkowski rank patterns) of width w with >=2 ranks."""
    # Generate all surjections from {0..w-1} onto {0..k-1} for k = 2..w
    def _rec(pos: int, k: int, used_mask: int, cur: list[int]) -> Iterable[tuple[int, ...]]:
        if pos == w:
            if used_mask == (1 << k) - 1:
                yield tuple(cur)
            return
        rem = w - pos
        missing = k - bin(used_mask).count("1")
        if rem < missing:
            return
        for val in range(k):
            cur.append(val)
            yield from _rec(pos + 1, k, used_mask | (1 << val), cur)
            cur.pop()

    for k in range(2, w + 1):
        yield from _rec(0, k, 0, [])


def gen_myszkowski() -> Iterable[tuple[str, list[int]]]:
    # 1. Kryptos-related keywords (STD and KRYPTOS rank order)
    for kw in MYSZKOWSKI_KEYWORDS:
        for aname, alpha in ALPHABETS.items():
            ranks = keyword_to_myszkowski_ranks(kw, alpha)
            src = myszkowski_src(ranks)
            verify_perm(src)
            yield f"mysz_kw({kw},{aname},fwd)", invert_perm(src)
            yield f"mysz_kw({kw},{aname},inv)", src

    # 2. All distinct Myszkowski rank patterns for widths 4..6
    for w in (4, 5, 6):
        for ranks in iter_weak_orderings(w):
            src = myszkowski_src(ranks)
            rstr = "".join(str(x) for x in ranks)
            yield f"mysz_w{w}({rstr},fwd)", invert_perm(src)
            yield f"mysz_w{w}({rstr},inv)", src


# =============================================================================
# Family B: Soviet VIC Disrupted (Triangular/Staircase) Transposition
# =============================================================================

VIC_KEYWORDS = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "MENGENLEHREUHR",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "TUTANKHAMEN",
    "ILLUSION",
    "IQLUSION",
    "DESPARATLY",
    "SHADOW",
    "LAYERTWO",
    "KOMPASS",
    "LODESTONE",
    "SNOWFALL",
    "HAYHANEN",
    "MOSCOW",
    "UNDERGROUND",
    "INVISIBLE",
    "INTERPRETATIU",
    "BETWEENSUBTLESHADING",
    "ITWASTOTALLYINVISIBLE",
    "EASTNORTHEASTBERLINCLOCK",
    "KRYPTOSABCDEFGHIJLMNQUVWXZ",
]


def vic_disrupted_src(
    col_order: list[int], inclusive: bool = True, length: int = N
) -> list[int]:
    """Soviet VIC triangular/staircase disrupted transposition.

    Fills grid in triangular blocks up to column k_1 (then k_1+1, ...),
    restarting at k_2, k_3, ... upon reaching the right edge; then fills
    remaining cells row-by-row; finally reads out by columns in col_order.
    """
    w = len(col_order)
    num_rows = (length + w - 1) // w

    tri_cells: list[tuple[int, int]] = []
    rem_cells: list[tuple[int, int]] = []

    k_idx = 0
    stop = col_order[0]
    for r in range(num_rows):
        row_len = min(w, length - r * w)
        if inclusive:
            cut = min(stop + 1, row_len)
        else:
            cut = min(stop, row_len)
        for c in range(cut):
            tri_cells.append((r, c))
        for c in range(cut, row_len):
            rem_cells.append((r, c))

        stop += 1
        if (inclusive and stop >= w) or (not inclusive and stop > w):
            k_idx = (k_idx + 1) % w
            stop = col_order[k_idx]

    write_order = tri_cells + rem_cells
    grid = [[-1] * w for _ in range(num_rows)]
    for pt_idx, (r, c) in enumerate(write_order):
        grid[r][c] = pt_idx

    src: list[int] = []
    for c in col_order:
        for r in range(num_rows):
            if r * w + c < length:
                src.append(grid[r][c])
    return src


def gen_vic_disrupted() -> Iterable[tuple[str, list[int]]]:
    rng = random.Random(202617)
    for w in range(7, 15):
        orders: list[tuple[str, list[int]]] = []
        seen_ord: set[tuple[int, ...]] = set()

        def _add(label: str, order: list[int]) -> None:
            t = tuple(order)
            if t not in seen_ord:
                seen_ord.add(t)
                orders.append((label, order))

        # Standard orders & cyclic shifts
        base = list(range(w))
        rev = list(reversed(base))
        for s in range(w):
            _add(f"id_s{s}", base[s:] + base[:s])
            _add(f"rev_s{s}", rev[s:] + rev[:s])
        # Even-odd & odd-even interleaved
        _add("even_odd", list(range(0, w, 2)) + list(range(1, w, 2)))
        _add("odd_even", list(range(1, w, 2)) + list(range(0, w, 2)))

        # Keyword column orders
        for kw in VIC_KEYWORDS:
            if len(kw) < w:
                ext = (kw * ((w // len(kw)) + 1))[:w]
            else:
                ext = kw[:w]
            for aname, alpha in ALPHABETS.items():
                _add(f"kw:{kw[:10]}:{aname}", keyword_to_col_order(ext, alpha))

        # Random sampled column orders
        for i in range(120):
            perm = list(range(w))
            rng.shuffle(perm)
            _add(f"rand{i}", perm)

        for label, order in orders:
            for incl in (True, False):
                btag = "inc" if incl else "exc"
                src = vic_disrupted_src(order, inclusive=incl)
                verify_perm(src)
                yield f"vic_w{w}({label},{btag},fwd)", invert_perm(src)
                yield f"vic_w{w}({label},{btag},inv)", src


# =============================================================================
# Family C: German Fleissner Turning Grille
# =============================================================================

def _rotate_cw(r: int, c: int, m: int, steps: int) -> tuple[int, int]:
    for _ in range(steps % 4):
        r, c = c, m - 1 - r
    return r, c


def fleissner_10x10_src(
    choices: list[int], ccw: bool = False, pad_start: bool = False
) -> list[int]:
    """10x10 Fleissner grille (25 orbits of size 4, 3 nulls -> 97 chars)."""
    m = 10
    holes0: list[tuple[int, int]] = []
    idx = 0
    for r in range(5):
        for c in range(5):
            holes0.append(_rotate_cw(r, c, m, choices[idx]))
            idx += 1

    rot_seq = (0, 3, 2, 1) if ccw else (0, 1, 2, 3)
    pos_seq: list[int] = []
    for rot in rot_seq:
        rotated = sorted(_rotate_cw(r, c, m, rot) for r, c in holes0)
        for rr, cc in rotated:
            pos_seq.append(rr * m + cc)

    grid = [-1] * 100
    active = pos_seq[3:] if pad_start else pos_seq[:97]
    for pt_idx, cell in enumerate(active):
        grid[cell] = pt_idx

    return [val for val in grid if val != -1]


def fleissner_7x7x2_src(
    choices1: list[int],
    choices2: list[int],
    ccw: bool = False,
    center_first: bool = False,
) -> list[int]:
    """Two 7x7 Fleissner grilles (49 + 48 = 97 chars, 1 null at block-2 center)."""
    m = 7
    rot_seq = (0, 3, 2, 1) if ccw else (0, 1, 2, 3)

    def _block_seq(choices: list[int], include_center: bool) -> list[int]:
        holes0: list[tuple[int, int]] = []
        idx = 0
        for r in range(3):
            for c in range(4):
                holes0.append(_rotate_cw(r, c, m, choices[idx]))
                idx += 1
        seq: list[int] = []
        if include_center and center_first:
            seq.append(3 * m + 3)
        for rot in rot_seq:
            rotated = sorted(_rotate_cw(r, c, m, rot) for r, c in holes0)
            for rr, cc in rotated:
                seq.append(rr * m + cc)
        if include_center and not center_first:
            seq.append(3 * m + 3)
        return seq

    seq1 = _block_seq(choices1, include_center=True)   # 49 cells
    seq2 = _block_seq(choices2, include_center=False)  # 48 cells (center is null)

    grid1 = [-1] * 49
    for pt_idx, cell in enumerate(seq1):
        grid1[cell] = pt_idx

    grid2 = [-1] * 49
    for offset, cell in enumerate(seq2):
        grid2[cell] = 49 + offset

    return [v for v in grid1 if v != -1] + [v for v in grid2 if v != -1]


def gen_fleissner() -> Iterable[tuple[str, list[int]]]:
    rng = random.Random(191817)

    # --- 10x10 structured + random valid grilles (1,000 grilles x 2 dirs = 2,000 perms) ---
    structured_10: list[tuple[str, list[int]]] = [
        ("quad0", [0] * 25),
        ("quad1", [1] * 25),
        ("diag_mod4", [(r + c) % 4 for r in range(5) for c in range(5)]),
        ("diff_mod4", [(r - c) % 4 for r in range(5) for c in range(5)]),
        ("row_mod4", [r % 4 for r in range(5) for _ in range(5)]),
        ("col_mod4", [c % 4 for _ in range(5) for c in range(5)]),
        ("checker", [((r + c) % 2) * 2 for r in range(5) for c in range(5)]),
        ("ring", [min(r, c) % 4 for r in range(5) for c in range(5)]),
        ("kryptos_mod4", [STD_ALPHABET.index(ch) % 4 for ch in KRYPTOS_ALPHABET[:25]]),
    ]
    for name, ch in structured_10:
        for ccw in (False, True):
            for pad_start in (False, True):
                dtag = "ccw" if ccw else "cw"
                ptag = "pstart" if pad_start else "pend"
                src = fleissner_10x10_src(ch, ccw=ccw, pad_start=pad_start)
                verify_perm(src)
                yield f"fl10({name},{dtag},{ptag},fwd)", invert_perm(src)
                yield f"fl10({name},{dtag},{ptag},inv)", src

    for i in range(964):
        ch = [rng.randrange(4) for _ in range(25)]
        ccw = (i % 2 == 1)
        pad_start = (i % 4 >= 2)
        src = fleissner_10x10_src(ch, ccw=ccw, pad_start=pad_start)
        if i == 0:
            verify_perm(src)
        yield f"fl10(rand{i},fwd)", invert_perm(src)
        yield f"fl10(rand{i},inv)", src

    # --- 7x7 x 2 structured + random valid grilles (1,000 grilles x 2 dirs = 2,000 perms) ---
    structured_7: list[tuple[str, list[int]]] = [
        ("quad0", [0] * 12),
        ("diag_mod4", [(r + c) % 4 for r in range(3) for c in range(4)]),
        ("diff_mod4", [(r - c) % 4 for r in range(3) for c in range(4)]),
        ("row_mod4", [r % 4 for r in range(3) for _ in range(4)]),
        ("col_mod4", [c % 4 for _ in range(3) for c in range(4)]),
        ("kryptos_mod4", [STD_ALPHABET.index(ch) % 4 for ch in KRYPTOS_ALPHABET[:12]]),
    ]
    for name, ch in structured_7:
        for ccw in (False, True):
            for cfirst in (False, True):
                src = fleissner_7x7x2_src(ch, ch, ccw=ccw, center_first=cfirst)
                verify_perm(src)
                yield f"fl7x2({name},same,fwd)", invert_perm(src)
                yield f"fl7x2({name},same,inv)", src

    for i in range(976):
        ch1 = [rng.randrange(4) for _ in range(12)]
        ch2 = ch1 if (i % 2 == 0) else [rng.randrange(4) for _ in range(12)]
        ccw = (i % 4 >= 2)
        src = fleissner_7x7x2_src(ch1, ch2, ccw=ccw, center_first=False)
        if i == 0:
            verify_perm(src)
        tag = "same" if (i % 2 == 0) else "indep"
        yield f"fl7x2(rand{i},{tag},fwd)", invert_perm(src)
        yield f"fl7x2(rand{i},{tag},inv)", src


# =============================================================================
# Family D: British SOE Double Columnar Transposition
# =============================================================================

SOE_KEYWORDS = [
    "KRYPTOS",        # 7
    "PALIMPSEST",     # 10
    "ABSCISSA",       # 8
    "BERLINCLOCK",    # 11
    "EASTNORTHEAST",  # 13
    "MENGENLEHREUHR", # 14
    "SANBORN",        # 7
    "SCHEIDT",        # 7
    "LANGLEY",        # 7
    "TUTANKHAMEN",    # 11
    "ILLUSION",       # 8
    "IQLUSION",       # 8
    "DESPARATLY",     # 10
    "SHADOW",         # 6
    "LIGHT",          # 5
    "LAYERTWO",       # 8
    "KOMPASS",        # 7
    "LODESTONE",      # 9
    "BERLIN",         # 6
    "CLOCK",          # 5
    "NORTH",          # 5
    "LONDON",         # 6
    "CHURCHILL",      # 9
    "BAKERSTREET",    # 11
]


def columnar_src(order: list[int], length: int = N) -> list[int]:
    w = len(order)
    num_rows = (length + w - 1) // w
    return [
        r * w + c
        for c in order
        for r in range(num_rows)
        if r * w + c < length
    ]


def gen_soe_double_columnar() -> Iterable[tuple[str, list[int]]]:
    for aname, alpha in ALPHABETS.items():
        single_srcs = {
            kw: columnar_src(keyword_to_col_order(kw, alpha))
            for kw in SOE_KEYWORDS
        }
        for kw1 in SOE_KEYWORDS:
            s1 = single_srcs[kw1]
            for kw2 in SOE_KEYWORDS:
                s2 = single_srcs[kw2]
                src = [s1[j] for j in s2]
                yield f"soe2({kw1}+{kw2},{aname},fwd)", invert_perm(src)
                yield f"soe2({kw1}+{kw2},{aname},inv)", src


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    tracker = Tracker()

    families = [
        ("A_Myszkowski", gen_myszkowski, False, False),
        ("B_VIC_Disrupted", gen_vic_disrupted, False, False),
        ("C_Fleissner", gen_fleissner, False, True),
        ("D_SOE_DoubleCol", gen_soe_double_columnar, True, False),
    ]

    print("=" * 76)
    print("Experiment H17: International Manual Transposition Hybrids (Kryptos K4)")
    print("=" * 76)

    for fname, gen_fn, inc_q12, chk_pioc in families:
        tf = time.perf_counter()
        run_in_batches(
            fname,
            gen_fn(),
            tracker,
            batch_size=1024,
            include_quagmire_12=inc_q12,
            check_pioc=chk_pioc,
        )
        dt = time.perf_counter() - tf
        best = tracker.family_best[fname]
        pure = tracker.family_best_pure[fname]
        key_str, pt = decrypt_candidate(best)
        ioc_val = index_of_coincidence(pt)
        print(
            f"\n[{fname}] perms={tracker.family_perms[fname]:,} "
            f"configs={tracker.family_configs[fname]:,} ({dt:.2f}s)"
        )
        print(
            f"  Pure best: {pure.matches}/24 ({pure.desc})"
        )
        print(
            f"  Best hit : {best.matches}/24 (excess={best.excess}, occ={best.occupied_residues}) "
            f"| {best.order} | {best.alphabet}/{best.mode} p={best.period} | {best.desc}"
        )
        print(
            f"  Key={key_str} | Decrypted IoC={ioc_val:.5f} | Preview={pt[:42]}..."
        )
        if chk_pioc:
            pval, pp, pdesc = tracker.family_best_pioc[fname]
            print(
                f"  Max periodic IoC (p=2..15): {pval:.5f} at p={pp} ({pdesc})"
            )

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 76)
    print("OVERALL SUMMARY")
    print("=" * 76)
    print(f"Total unique transpositions : {tracker.total_perms:,}")
    print(f"Total cipher configurations : {tracker.total_configs:,}")
    print(f"Perfect 24/24 crib hits     : {len(tracker.perfect_hits)}")
    print(f"Elapsed time                : {elapsed:.2f}s")

    assert tracker.best_overall is not None
    bo = tracker.best_overall
    key_bo, pt_bo = decrypt_candidate(bo)
    ioc_bo = index_of_coincidence(pt_bo)
    print(
        f"\nBest overall: {bo.matches}/24 (excess={bo.excess}, occ={bo.occupied_residues}) "
        f"| {bo.family} | {bo.order} | {bo.alphabet}/{bo.mode} p={bo.period}"
    )
    print(f"  Desc: {bo.desc}")
    print(f"  Key : {key_bo} | IoC={ioc_bo:.5f}")
    print(f"  PT  : {pt_bo}")

    assert tracker.best_excess is not None
    be = tracker.best_excess
    key_be, pt_be = decrypt_candidate(be)
    ioc_be = index_of_coincidence(pt_be)
    print(
        f"\nBest excess : {be.matches}/24 (excess={be.excess}, occ={be.occupied_residues}) "
        f"| {be.family} | {be.order} | {be.alphabet}/{be.mode} p={be.period}"
    )
    print(f"  Desc: {be.desc}")
    print(f"  Key : {key_be} | IoC={ioc_be:.5f}")


if __name__ == "__main__":
    main()
