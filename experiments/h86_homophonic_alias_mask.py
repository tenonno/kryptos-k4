"""Experiment H86: 26-Letter Internal Homophonic Alias Masking x Polyalphabetic & Transposition.

Models Ed Scheidt's "disguise English" via 26-letter internal homophonic aliasing:
  - K4's 24 official crib characters (EASTNORTHEAST, BERLINCLOCK) use only 13 distinct
    letters {A,B,C,E,H,I,K,L,N,O,R,S,T}, containing ZERO occurrences of J,Q,X,Z,V
    (and also zero F,G,M,P,U,W,Y,D).
  - If rare letters act as homophonic aliases for high-frequency letters (e.g. J,Q,X,Z,V
    for E,T,A,O,I), a single aliasing layer drops English IoC from ~0.067 down to ~0.036-0.042
    (matching K4's 0.0361) while masking exact crib matches.

Structure:
  0. Synthetic Self-Test:
     - Verifies that an English 97-char plaintext with EASTNORTHEAST / BERLINCLOCK,
       homophonically aliased (JQXZV -> ETAOI at ~50%, dropping IoC to ~0.040) and
       encrypted with Vigenere (and separately Transposition + Vigenere), is cleanly
       detected (24/24 alias-crib match + collapsed IoC > 0.062).
  1. Part A: Alias-Set Crib Satisfaction + Collapsed English IoC across Periodic Polyalphabetic
     - A1: Kryptos keyword bank (75 keywords x STD/KRYPTOS x Vig/Beau/Var) x 140+ structured
           alias maps (all 120 bijections JQXZV->ETAOI, 4/6/8/10/12-alias, KRYPTOS-derived)
           + optimal data-driven alias search (RARE_5, RARE_6K, RARE_12).
     - A2: Arbitrary periodic polyalphabetic (p = 1..15 x STD/KRYPTOS x Vig/Beau/Var) x
           140+ structured alias maps (exact globally optimal periodic key per map).
     - A3: Arbitrary periodic polyalphabetic (p = 1..10 x STD/KRYPTOS x Vig/Beau/Var) x
           optimal data-driven alias search (alternating coordinate ascent over RARE_5 / RARE_12).
  2. Part B: Key-Independent Homophonic Signature (Consistent <=2-to-1 Partition on 24 Cribs)
     - B1: Kryptos keyword bank (75 keywords x 2 alphabets x 3 modes) -> exact <=2-to-1
           disjoint partition score on the 24 crib positions + collapsed IoC (26->14..21).
     - B2: Columnar transpositions w = 2..6 (872 perms, both directions) x core Kryptos
           keywords (24 keywords x 2 alphabets x 3 modes) -> <=2-to-1 partition score + IoC.
     - B3: Columnar transpositions w = 2..6 x periodic p = 1..8 (within-coset disjointness
           + optimal periodic alignment for <=2-to-1 homophonic signature).
  3. Part C: Transposition (w = 2..6 Columnar + K3 Grid Rotations) x Homophonic Alias x Periodic
     - C1: ~950 transpositions (Sub-then-Trans & Trans-then-Sub) x core Kryptos keywords
           x structured + data-driven alias maps.
     - C2: ~950 transpositions x arbitrary periodic p = 1..8 (STD/KRYPTOS x Vig/Beau/Var)
           x canonical alias maps (5-alias, 6-alias, 6K-alias, 8-alias, RARE_5 bound).
  4. Monte Carlo Null Baseline for each part (random uniform 97-char ciphertexts).
"""

from __future__ import annotations

import itertools
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Ensure workspace root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
)

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # len 24
CRIB_STD_IDX = np.array([STD_ALPHABET.index(CRIB_CHARS[int(p)]) for p in CRIB_POS], dtype=np.int32)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vig", "beau", "var")

# Precompute English monogram log-probabilities indexed by STD (0..25)
ENG_LOG_PROB = np.array(
    [math.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET], dtype=np.float64
)
ENG_EXPECTED_97 = np.array(
    [N * (ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET], dtype=np.float64
)

# Top 50 English bigrams for orthogonal Englishness scoring (fraction of 96 bigrams in top-50)
TOP_BIGRAMS = {
    "TH", "HE", "IN", "ER", "AN", "RE", "ON", "AT", "EN", "ND",
    "TI", "ES", "OR", "TE", "OF", "ED", "IS", "IT", "AL", "AR",
    "ST", "TO", "NT", "NG", "SE", "HA", "AS", "OU", "IO", "LE",
    "VE", "CO", "ME", "DE", "HI", "RI", "RO", "IC", "NE", "EA",
    "RA", "CE", "LI", "CH", "LL", "BE", "MA", "SI", "OM", "UR",
}
BIGRAM_LUT = np.zeros((26, 26), dtype=np.int8)
for _bg in TOP_BIGRAMS:
    BIGRAM_LUT[STD_ALPHABET.index(_bg[0]), STD_ALPHABET.index(_bg[1])] = 1

# Curated Kryptos keyword bank (75 keywords)
KRYPTOS_KEYWORDS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID",
    "MEMORY", "VIRTUAL", "INVISIBLE", "IQLUSION", "DESPARATLY", "BERLIN",
    "CLOCK", "BERLINCLOCK", "EAST", "NORTHEAST", "EASTNORTHEAST",
    "WELTZEITUHR", "ALEXANDERPLATZ", "LANGLEY", "VIRGINIA", "SANBORN",
    "SCHEIDT", "WEBSTER", "CARTER", "TUTANKHAMUN", "EGYPT", "TOMB",
    "UNDERGROUND", "BURIED", "MAGNETIC", "COMPASS", "LODESTONE", "LAYER",
    "CODE", "CIPHER", "SECRET", "MESSAGE", "POSITION", "DEGREES",
    "MINUTES", "SECONDS", "NORTH", "WEST", "SOUTH", "INTERPRETATU",
    "VIRTUALLY", "SUBTLE", "SHADING", "ABSENCE", "LIGHT", "NUANCE",
    "SLOWLY", "REMAINS", "PASSAGE", "DEBRIS", "CHAMBER", "DOORWAY",
    "WONDERFUL", "THINGS", "COPPER", "GRANITE", "QUARTZ", "PETRIFIED",
    "FOUNTAIN", "MORSE", "ENIGMA", "VIGENERE", "MATRIX", "MASKING",
    "DISGUISE", "HOMOPHONIC", "ALIAS", "FIVE", "SEVEN",
]

CORE_KEYWORDS: list[str] = KRYPTOS_KEYWORDS[:24]

# Rare letter pools (STD indices)
RARE_5_CHARS = "JQXZV"
RARE_6K_CHARS = "JQXZVK"
RARE_12_CHARS = "JQXZVWYFMPGU"
RARE_5_IDX = np.array([STD_ALPHABET.index(c) for c in RARE_5_CHARS], dtype=np.int32)
RARE_6K_IDX = np.array([STD_ALPHABET.index(c) for c in RARE_6K_CHARS], dtype=np.int32)
RARE_12_IDX = np.array([STD_ALPHABET.index(c) for c in RARE_12_CHARS], dtype=np.int32)

# Unique crib letters (13 distinct letters)
UNIQUE_CRIB_STD = sorted(set(int(x) for x in CRIB_STD_IDX))  # 13 letters
CRIB_POS_BY_LETTER: dict[int, np.ndarray] = {
    c: np.where(CRIB_STD_IDX == c)[0].astype(np.int32) for c in UNIQUE_CRIB_STD
}


@dataclass
class AliasMap:
    name: str
    mapping: dict[str, str]  # alias_char -> base_char
    collapse_lut: np.ndarray  # shape (26,) STD idx -> STD idx
    allowed_mask: np.ndarray  # shape (24, 26) bool: allowed decrypted STD letter at each crib pos
    num_aliases: int


def make_alias_map(name: str, mapping: dict[str, str]) -> AliasMap:
    collapse_lut = np.arange(26, dtype=np.int32)
    for a, b in mapping.items():
        collapse_lut[STD_ALPHABET.index(a)] = STD_ALPHABET.index(b)
    # Build allowed_mask[j, d] = True iff decrypted STD letter d is allowed at crib j
    allowed_mask = np.zeros((len(CRIB_POS), 26), dtype=np.bool_)
    rev: dict[int, list[int]] = {}
    for a, b in mapping.items():
        rev.setdefault(STD_ALPHABET.index(b), []).append(STD_ALPHABET.index(a))
    for j, c_idx in enumerate(CRIB_STD_IDX):
        allowed_mask[j, c_idx] = True
        for a_idx in rev.get(int(c_idx), []):
            allowed_mask[j, a_idx] = True
    return AliasMap(
        name=name,
        mapping=mapping,
        collapse_lut=collapse_lut,
        allowed_mask=allowed_mask,
        num_aliases=len(mapping),
    )


def build_structured_alias_maps() -> list[AliasMap]:
    maps: list[AliasMap] = []

    # 1. 4-alias maps (JQXZ -> ETAO)
    maps.append(make_alias_map("4a_freq_XZQJ->ETAO", {"X": "E", "Z": "T", "Q": "A", "J": "O"}))
    maps.append(make_alias_map("4a_alpha_JQXZ->ETAO", {"J": "E", "Q": "T", "X": "A", "Z": "O"}))
    maps.append(make_alias_map("4a_rev_ZXQJ->ETAO", {"Z": "E", "X": "T", "Q": "A", "J": "O"}))

    # 2. All 120 bijections of 5-alias (JQXZV -> ETAOI)
    rare5 = list("JQXZV")
    high5 = list("ETAOI")
    for perm in itertools.permutations(rare5):
        mp = {perm[i]: high5[i] for i in range(5)}
        label = "5a_" + "".join(perm) + "->ETAOI"
        maps.append(make_alias_map(label, mp))

    # 3. 6-alias maps (JQXZVK -> ETAOIN and JQXZVW -> ETAOIN)
    maps.append(make_alias_map("6a_freq_XZQJVK->ETAOIN", dict(zip("XZQJVK", "ETAOIN"))))
    maps.append(make_alias_map("6a_alpha_JQXZVK->ETAOIN", dict(zip("JQXZVK", "ETAOIN"))))
    maps.append(make_alias_map("6a_rev_ZXQVKJ->ETAOIN", dict(zip("ZXQVKJ", "ETAOIN"))))
    maps.append(make_alias_map("6a_freq_XZQJVW->ETAOIN", dict(zip("XZQJVW", "ETAOIN"))))
    maps.append(make_alias_map("6a_alpha_JQXZVW->ETAOIN", dict(zip("JQXZVW", "ETAOIN"))))
    maps.append(make_alias_map("6a_rev_ZXQVWJ->ETAOIN", dict(zip("ZXQVWJ", "ETAOIN"))))

    # 4. 8-alias maps
    maps.append(make_alias_map("8a_freq_XZQJVWYF->ETAOINSR", dict(zip("XZQJVWYF", "ETAOINSR"))))
    maps.append(make_alias_map("8a_alpha_JQXZVWYF->ETAOINSR", dict(zip("JQXZVWYF", "ETAOINSR"))))
    maps.append(make_alias_map("8a_freq_XZQJVWYK->ETAOINSR", dict(zip("XZQJVWYK", "ETAOINSR"))))

    # 5. 10-alias & 12-alias maps (all disjoint from CRIB_LETTERS)
    maps.append(make_alias_map("10a_freq_XZQJVWYFMG->ETAOINSRHL", dict(zip("XZQJVWYFMG", "ETAOINSRHL"))))
    maps.append(make_alias_map("12a_freq_XZQJVWYFMPGU->ETAOINSRHLDC", dict(zip("XZQJVWYFMPGU", "ETAOINSRHLDC"))))

    # 6. KRYPTOS-alphabet derived alias maps
    maps.append(make_alias_map("KRY_tail5_UVWXZ->ETAOI", dict(zip("UVWXZ", "ETAOI"))))
    maps.append(make_alias_map("KRY_tail5rev_ZXWVU->ETAOI", dict(zip("ZXWVU", "ETAOI"))))
    maps.append(make_alias_map("KRY_tail6_QUVWXZ->ETAOIN", dict(zip("QUVWXZ", "ETAOIN"))))
    maps.append(make_alias_map("KRY_tail6rev_ZXWVUQ->ETAOIN", dict(zip("ZXWVUQ", "ETAOIN"))))
    maps.append(make_alias_map("KRY_tail7_NQUVWXZ->KRYPTOS", dict(zip("NQUVWXZ", "KRYPTOS"))))
    maps.append(make_alias_map("KRY_tail5_UVWXZ->KRYPT", dict(zip("UVWXZ", "KRYPT"))))
    maps.append(make_alias_map("KRY_tail8_LMNQUVWX->ETAOINSR", dict(zip("LMNQUVWX", "ETAOINSR"))))

    return maps


def alphabet_to_std_lut(alphabet: str) -> np.ndarray:
    """Map index in `alphabet` (0..25) to index in STD_ALPHABET (0..25)."""
    return np.array([STD_ALPHABET.index(ch) for ch in alphabet], dtype=np.int32)


def encode_arr(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int32)


def decode_std(arr: np.ndarray) -> str:
    return "".join(STD_ALPHABET[int(x)] for x in arr)


def decrypt_in_alpha(ct_arr: np.ndarray, key_arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (ct_arr - key_arr) % 26
    if mode == "beau":
        return (key_arr - ct_arr) % 26
    if mode == "var":
        return (ct_arr + key_arr) % 26
    raise ValueError(mode)


def encrypt_in_alpha(pt_arr: np.ndarray, key_arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (pt_arr + key_arr) % 26
    if mode == "beau":
        return (key_arr - pt_arr) % 26
    if mode == "var":
        return (pt_arr - key_arr) % 26
    raise ValueError(mode)


def ioc_from_std_arr(arr: np.ndarray) -> float:
    counts = np.bincount(arr, minlength=26)
    n = len(arr)
    if n < 2:
        return 0.0
    return float(np.sum(counts * (counts - 1)) / (n * (n - 1)))


def stats_from_std_arr(arr: np.ndarray) -> tuple[float, float, float, float]:
    """Return (ioc, monogram_ll, chi2, bigram_hit_rate) for a 97-char STD-indexed array."""
    counts = np.bincount(arr, minlength=26)
    n = len(arr)
    ioc = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))
    ll = float(np.sum(counts * ENG_LOG_PROB) / n)
    chi2 = float(np.sum(((counts - ENG_EXPECTED_97) ** 2) / ENG_EXPECTED_97))
    bg_rate = float(np.mean(BIGRAM_LUT[arr[:-1], arr[1:]]))
    return ioc, ll, chi2, bg_rate


def optimal_data_driven_alias(
    pt_std: np.ndarray, rare_pool: np.ndarray
) -> tuple[int, dict[int, int], np.ndarray]:
    """Given decrypted STD-indexed text `pt_std`, find the optimal consistent function
    from `rare_pool` -> crib letters maximizing alias-crib match on CRIB_POS.

    Returns (best_crib_match, alias_map_int, collapsed_pt_std).
    """
    crib_dec = pt_std[CRIB_POS]
    exact_mask = crib_dec == CRIB_STD_IDX
    exact_hits = int(np.sum(exact_mask))

    # For each rare letter r in rare_pool, count how often it appears at non-exact crib pos with crib c
    # Note: a rare letter can map to at most ONE target crib letter c.
    # If r is itself a crib letter (e.g. K in RARE_6K), it only needs to cover non-exact positions.
    alias_map: dict[int, int] = {}
    extra_hits = 0
    for r in rare_pool:
        r_int = int(r)
        idxs = np.where((crib_dec == r_int) & (~exact_mask))[0]
        if len(idxs) == 0:
            continue
        targets = CRIB_STD_IDX[idxs]
        vals, cnts = np.unique(targets, return_counts=True)
        best_j = int(np.argmax(cnts))
        alias_map[r_int] = int(vals[best_j])
        extra_hits += int(cnts[best_j])

    lut = np.arange(26, dtype=np.int32)
    for r_int, t_int in alias_map.items():
        lut[r_int] = t_int
    collapsed = lut[pt_std]
    return exact_hits + extra_hits, alias_map, collapsed


def homophonic_2to1_signature(pt_std: np.ndarray) -> tuple[int, int, float, np.ndarray]:
    """Key-independent <=2-to-1 homophonic partition score on the 24 crib positions.

    Each decrypted symbol `d` appearing in the 24 crib positions is assigned to its majority
    plaintext crib letter `c*(d)` (enforcing disjointness across plaintext letters).
    Each plaintext crib letter `c` keeps at most its top 2 assigned decrypted symbols.

    Returns:
      - score (0..24): max crib positions consistent with a disjoint <=2-to-1 homophonic map
      - num_merges: number of crib-induced alias merges (number of symbols merged into primary)
      - collapsed_ioc: IoC of full 97-char text after collapsing those crib-induced pairs
      - collapsed_arr: collapsed 97-char STD-indexed array
    """
    crib_dec = pt_std[CRIB_POS]
    # Count (d, c) occurrences on the 24 crib positions
    assigned: dict[int, list[tuple[int, int]]] = {}  # c -> list of (count, d)
    for d in np.unique(crib_dec):
        d_int = int(d)
        c_vals = CRIB_STD_IDX[crib_dec == d_int]
        vals, cnts = np.unique(c_vals, return_counts=True)
        best_idx = int(np.argmax(cnts))
        best_c = int(vals[best_idx])
        best_cnt = int(cnts[best_idx])
        assigned.setdefault(best_c, []).append((best_cnt, d_int))

    score = 0
    lut = np.arange(26, dtype=np.int32)
    num_merges = 0
    for c_int, pairs in assigned.items():
        pairs.sort(reverse=True)
        top2 = pairs[:2]
        score += sum(cnt for cnt, _ in top2)
        if len(top2) == 2:
            # Merge the secondary symbol into the primary symbol
            primary_d = top2[0][1]
            secondary_d = top2[1][1]
            lut[secondary_d] = primary_d
            num_merges += 1

    collapsed = lut[pt_std]
    return score, num_merges, ioc_from_std_arr(collapsed), collapsed


def greedy_collapse_to_k(arr: np.ndarray, target_alphabet_size: int) -> float:
    """Compute max IoC achievable by merging (26 - target_alphabet_size) pairs of symbols.
    Used for Part B diagnostics (comparing K4 vs null baseline at fixed alphabet size).
    """
    counts = np.sort(np.bincount(arr, minlength=26))[::-1].copy()
    merges = 26 - target_alphabet_size
    # To maximize sum(c_i * (c_i - 1)), greedily merge the largest remaining non-top counts into top counts
    # Wait: merging into the single largest bucket strictly maximizes sum(c*(c-1)), which is trivial!
    # Instead, for 1-to-1 homophonic aliasing (each alias merges into a DISTINCT base letter),
    # pair the k largest counts with the next k largest counts (or smallest -> largest).
    # Pairing top-k with next-k maximizes sum of squares under 1-to-1 disjoint pairs!
    paired = counts.copy()
    for i in range(min(merges, 13)):
        paired[i] += paired[merges + i] if (merges + i) < 26 else 0
        if (merges + i) < 26:
            paired[merges + i] = 0
    n = len(arr)
    return float(np.sum(paired * (paired - 1)) / (n * (n - 1)))


# =============================================================================
# Transposition Generators (Columnar w = 2..6 + K3 Grid Rotations)
# =============================================================================

def columnar_decrypt_perm(n: int, width: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Return permutation `p` such that `plain[i] = cipher[p[i]]` for standard columnar
    transposition (written row-by-row into `width` columns, read column-by-column in `col_order`).
    """
    full_rows, rem = divmod(n, width)
    col_lens = [full_rows + (1 if c < rem else 0) for c in range(width)]
    # Start offset of each column in the ciphertext (which is read in col_order)
    offsets = {}
    pos = 0
    for c in col_order:
        offsets[c] = pos
        pos += col_lens[c]
    perm = np.empty(n, dtype=np.int32)
    for i in range(n):
        r, c = divmod(i, width)
        perm[i] = offsets[c] + r
    return perm


def invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=np.int32)
    return inv


def generate_columnar_perms(n: int, widths: tuple[int, ...] = (2, 3, 4, 5, 6)) -> list[tuple[str, np.ndarray]]:
    perms: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = set()
    for w in widths:
        for order in itertools.permutations(range(w)):
            p = columnar_decrypt_perm(n, w, order)
            b = p.tobytes()
            if b not in seen:
                seen.add(b)
                perms.append((f"col_w{w}_{''.join(map(str, order))}", p))
    return perms


def grid_rotation_perm(n: int, rows: int, cols: int, rot_k: int) -> np.ndarray:
    """Write 0..n-1 row-by-row into (rows x cols) grid (with -1 padding), rotate 90 deg CCW
    `rot_k` times, and read out non-negative entries row-by-row.
    """
    grid = np.full((rows, cols), -1, dtype=np.int32)
    flat = grid.ravel()
    flat[:n] = np.arange(n, dtype=np.int32)
    rot = np.rot90(grid, k=rot_k)
    out = rot.ravel()
    return out[out >= 0]


def generate_k3_rotation_perms(n: int) -> list[tuple[str, np.ndarray]]:
    """Generate K3-style single and double 90/180/270-degree grid rotations for n = 97."""
    dims = [
        (7, 14), (14, 7), (8, 13), (13, 8), (9, 11), (11, 9),
        (10, 10), (6, 17), (17, 6), (5, 20), (20, 5), (4, 25), (25, 4),
    ]
    perms: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = set()
    singles: list[tuple[str, np.ndarray]] = []
    for r, c in dims:
        if r * c < n:
            continue
        for k in (1, 2, 3):
            p = grid_rotation_perm(n, r, c, k)
            b = p.tobytes()
            if b not in seen:
                seen.add(b)
                name = f"rot_{r}x{c}_k{k}"
                perms.append((name, p))
                singles.append((name, p))
            p_inv = invert_perm(p)
            bi = p_inv.tobytes()
            if bi not in seen:
                seen.add(bi)
                perms.append((f"rot_{r}x{c}_k{k}_inv", p_inv))

    # Double K3-style rotations on the most K3-like near-square grids
    core_dims = [(7, 14), (14, 7), (8, 13), (13, 8), (9, 11), (11, 9), (10, 10)]
    for r1, c1 in core_dims:
        p1 = grid_rotation_perm(n, r1, c1, 1)
        for r2, c2 in core_dims:
            if (r1, c1) == (r2, c2):
                continue
            p2 = grid_rotation_perm(n, r2, c2, 1)
            comp = p1[p2]
            b = comp.tobytes()
            if b not in seen:
                seen.add(b)
                perms.append((f"drot_{r1}x{c1}_{r2}x{c2}", comp))
    return perms


# =============================================================================
# Fast Vectorized Periodic Key Solver for Alias Maps
# =============================================================================

def solve_periodic_for_alias_map(
    ct_alpha: np.ndarray,
    alpha_to_std: np.ndarray,
    mode: str,
    period: int,
    alias_map: AliasMap,
    crib_pos: np.ndarray = CRIB_POS,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Find the globally optimal periodic key of length `period` maximizing:
       1. alias-crib match on `crib_pos`
       2. tie-break: collapsed English monogram log-likelihood per coset.

    Returns (crib_score, key_arr_len_p, collapsed_pt_std).
    """
    key = np.empty(period, dtype=np.int32)
    total_score = 0
    shifts = np.arange(26, dtype=np.int32)[:, None]  # (26, 1)
    collapse_lut = alias_map.collapse_lut
    allowed_mask = alias_map.allowed_mask

    # Pre-group crib indices by residue mod period
    crib_res = crib_pos % period

    for r in range(period):
        coset_idx = np.arange(r, N, period, dtype=np.int32)
        c_vals = ct_alpha[coset_idx][None, :]  # (1, L)
        if mode == "vig":
            dec_alpha = (c_vals - shifts) % 26
        elif mode == "beau":
            dec_alpha = (shifts - c_vals) % 26
        else:
            dec_alpha = (c_vals + shifts) % 26
        dec_std = alpha_to_std[dec_alpha]  # (26, L)

        # Crib score for each of 26 shifts in this coset
        j_in_r = np.where(crib_res == r)[0]
        if len(j_in_r) > 0:
            # Position within coset is crib_pos[j] // period
            local_pos = crib_pos[j_in_r] // period
            dec_at_cribs = dec_std[:, local_pos]  # (26, m)
            # allowed_mask[j_in_r, dec_at_cribs] -> (26, m)
            hits = allowed_mask[j_in_r[None, :], dec_at_cribs]
            scores = np.sum(hits, axis=1)  # (26,)
            max_s = int(np.max(scores))
            total_score += max_s
            cand_k = np.where(scores == max_s)[0]
        else:
            cand_k = np.arange(26, dtype=np.int32)

        if len(cand_k) == 1:
            key[r] = int(cand_k[0])
        else:
            # Tie-break by collapsed English monogram log-likelihood
            coll = collapse_lut[dec_std[cand_k]]  # (C, L)
            lls = np.sum(ENG_LOG_PROB[coll], axis=1)
            key[r] = int(cand_k[int(np.argmax(lls))])

    # Decrypt full text with optimal key
    key_stream = key[np.arange(N) % period]
    dec_full_alpha = decrypt_in_alpha(ct_alpha, key_stream, mode)
    dec_full_std = alpha_to_std[dec_full_alpha]
    collapsed_std = collapse_lut[dec_full_std]
    return total_score, key, collapsed_std


def solve_periodic_data_driven(
    ct_alpha: np.ndarray,
    alpha_to_std: np.ndarray,
    mode: str,
    period: int,
    rare_pool: np.ndarray,
    n_iters: int = 5,
) -> tuple[int, dict[int, int], np.ndarray]:
    """Find a high-scoring periodic key of length `period` + consistent data-driven alias map
    from `rare_pool` -> crib letters via alternating optimization.
    """
    # Step 0: Initialize using the exact upper-bound mask where ANY letter in rare_pool is allowed
    ub_mask = np.zeros((len(CRIB_POS), 26), dtype=np.bool_)
    for j, c_idx in enumerate(CRIB_STD_IDX):
        ub_mask[j, c_idx] = True
        ub_mask[j, rare_pool] = True

    ub_map = AliasMap(
        name="ub",
        mapping={},
        collapse_lut=np.arange(26, dtype=np.int32),
        allowed_mask=ub_mask,
        num_aliases=len(rare_pool),
    )
    _, key, _ = solve_periodic_for_alias_map(ct_alpha, alpha_to_std, mode, period, ub_map)

    best_score = -1
    best_alias: dict[int, int] = {}
    best_collapsed = np.zeros(N, dtype=np.int32)

    for _ in range(n_iters):
        key_stream = key[np.arange(N) % period]
        dec_std = alpha_to_std[decrypt_in_alpha(ct_alpha, key_stream, mode)]
        score, alias_dict, collapsed = optimal_data_driven_alias(dec_std, rare_pool)
        if score > best_score or (
            score == best_score and ioc_from_std_arr(collapsed) > ioc_from_std_arr(best_collapsed)
        ):
            best_score = score
            best_alias = alias_dict
            best_collapsed = collapsed

        # Convert alias_dict to AliasMap and re-solve periodic key
        str_map = {STD_ALPHABET[k]: STD_ALPHABET[v] for k, v in alias_dict.items()}
        cur_map = make_alias_map("iter", str_map)
        new_score, new_key, new_collapsed = solve_periodic_for_alias_map(
            ct_alpha, alpha_to_std, mode, period, cur_map
        )
        if new_score > best_score or (
            new_score == best_score and ioc_from_std_arr(new_collapsed) > ioc_from_std_arr(best_collapsed)
        ):
            best_score = new_score
            best_alias = alias_dict
            best_collapsed = new_collapsed
        if np.array_equal(new_key, key):
            break
        key = new_key

    return best_score, best_alias, best_collapsed


# =============================================================================
# 0. Synthetic Self-Test
# =============================================================================

def run_synthetic_selftest(alias_maps: list[AliasMap]) -> bool:
    print("=" * 72)
    print("0. SYNTHETIC SELF-TEST (Homophonic Aliasing JQXZV -> ETAOI + Vigenere)")
    print("=" * 72)

    # Purely synthetic 97-char English plaintext with EASTNORTHEAST (21..33) & BERLINCLOCK (63..73)
    synth_pt = (
        "BENEATHTHEOLDSTONEWAY" + "EASTNORTHEAST"
        + "AFAROFFSHADOWMOVEDPASTTHETREE" + "BERLINCLOCK"
        + "TOLDTHETIMEINTHEEVENING"
    )
    assert len(synth_pt) == 97, f"len={len(synth_pt)}"
    assert check_cribs(synth_pt) == (24, 24), check_cribs(synth_pt)
    raw_ioc = index_of_coincidence(synth_pt)

    # Randomly replace E->X, T->Z, A->Q, O->J, I->V with probability 0.50
    rng = np.random.default_rng(7)
    enc_alias = {"E": "X", "T": "Z", "A": "Q", "O": "J", "I": "V"}
    aliased_chars = [
        enc_alias[ch] if (ch in enc_alias and rng.random() < 0.50) else ch
        for ch in synth_pt
    ]
    aliased_pt = "".join(aliased_chars)
    aliased_ioc = index_of_coincidence(aliased_pt)
    naive_crib = check_cribs(aliased_pt)[0]

    # Case 1: Encrypt aliased_pt with Vigenere (key=PALIMPSEST, KRYPTOS alphabet, period 10)
    k_alpha = KRYPTOS_ALPHABET
    a2s = alphabet_to_std_lut(k_alpha)
    pt_a = encode_arr(aliased_pt, k_alpha)
    key_word = "PALIMPSEST"
    key_a = encode_arr(key_word, k_alpha)
    key_stream = key_a[np.arange(N) % len(key_word)]
    ct1_a = encrypt_in_alpha(pt_a, key_stream, "vig")
    ct1_str = "".join(k_alpha[int(x)] for x in ct1_a)
    ct1_ioc = index_of_coincidence(ct1_str)

    # Run Part A1 (keyword) + Part A2 (periodic p=10) + Part B (2-to-1) on ct1
    # Check exact alias map detection
    best_a2_score = 0
    best_a2_ioc = 0.0
    best_a2_name = ""
    best_a2_bg = 0.0
    for am in alias_maps:
        if am.num_aliases != 5:
            continue
        sc, _, coll = solve_periodic_for_alias_map(ct1_a, a2s, "vig", 10, am)
        ioc_c, _, _, bg_c = stats_from_std_arr(coll)
        if (sc, ioc_c) > (best_a2_score, best_a2_ioc):
            best_a2_score = sc
            best_a2_ioc = ioc_c
            best_a2_name = am.name
            best_a2_bg = bg_c

    # Also test Part B (key-independent 2-to-1) after peeling PALIMPSEST
    dec1_std = a2s[decrypt_in_alpha(ct1_a, key_stream, "vig")]
    b_score, b_merges, b_ioc, _ = homophonic_2to1_signature(dec1_std)

    # Case 2: Transposition (w=5 columnar) + Vigenere (period 7, STD alphabet)
    perm_w5 = columnar_decrypt_perm(N, 5, (2, 0, 4, 1, 3))
    inv_w5 = invert_perm(perm_w5)
    # Sub-then-Trans: Vigenere encrypt with key KRYPTOS (len 7, STD), then apply inv_w5
    pt_std = encode_arr(aliased_pt, STD_ALPHABET)
    k7 = encode_arr("KRYPTOS", STD_ALPHABET)[np.arange(N) % 7]
    sub_ct = encrypt_in_alpha(pt_std, k7, "vig")
    ct2_std = sub_ct[inv_w5]  # so ct2_std[perm_w5] == sub_ct
    # Undo perm_w5 and solve periodic p=7 with true alias map
    true_am = make_alias_map("5a_XZQJV->ETAOI", {"X": "E", "Z": "T", "Q": "A", "J": "O", "V": "I"})
    c2_score, _, c2_coll = solve_periodic_for_alias_map(
        ct2_std[perm_w5], np.arange(26, dtype=np.int32), "vig", 7, true_am
    )
    c2_ioc = ioc_from_std_arr(c2_coll)

    print(f"  Raw English PT IoC          : {raw_ioc:.4f} (cribs 24/24)")
    print(f"  After 50% JQXZV->ETAOI alias: IoC={aliased_ioc:.4f}, naive exact cribs={naive_crib}/24")
    print(f"  Case 1 CT (Vig PALIMPSEST)  : IoC={ct1_ioc:.4f}")
    print(f"    -> Part A2 (p=10, 120 maps): best={best_a2_score}/24 ({best_a2_name}), "
          f"collapsed IoC={best_a2_ioc:.4f}, bigram_rate={best_a2_bg:.3f}")
    print(f"    -> Part B  (2-to-1 sig)    : score={b_score}/24, merges={b_merges}, collapsed IoC={b_ioc:.4f}")
    print(f"  Case 2 CT (w=5 Col + Vig p=7): best={c2_score}/24, collapsed IoC={c2_ioc:.4f}")

    ok = (
        naive_crib < 20
        and best_a2_score == 24
        and best_a2_ioc > 0.062
        and b_score == 24
        and c2_score == 24
        and c2_ioc > 0.062
    )
    print(f"  SELF-TEST RESULT: {'PASS' if ok else 'FAIL'}\n")
    return ok


# =============================================================================
# Part A: Alias-Set Crib Satisfaction + Collapsed IoC (Keywords & Periodic p=1..15)
# =============================================================================

def run_part_a(
    ct_text: str,
    alias_maps: list[AliasMap],
    verbose: bool = True,
) -> dict:
    tested = 0
    best_kw = (0, 0.0, -99.0, 0.0, "")
    best_kw_dd = (0, 0.0, -99.0, 0.0, "")
    best_per_by_p: dict[int, tuple[int, float, float, float, str]] = {}
    best_per_overall = (0, 0.0, -99.0, 0.0, "")
    best_per_24_ioc = (0.0, -99.0, 0.0, "")
    best_dd_per = (0, 0.0, -99.0, 0.0, "")

    # Pre-stack allowed_mask and collapse_lut for fast vectorized keyword testing
    n_maps = len(alias_maps)
    all_allowed = np.stack([am.allowed_mask for am in alias_maps], axis=0)  # (M, 24, 26)
    crib_arange = np.arange(len(CRIB_POS), dtype=np.int32)

    # A1: Kryptos Keyword Bank x 2 alphabets x 3 modes x all structured + data-driven alias maps
    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        for kw in KRYPTOS_KEYWORDS:
            kw_a = encode_arr(kw, alpha)
            ks = kw_a[np.arange(N) % len(kw)]
            for mode in MODES:
                dec_std = a2s[decrypt_in_alpha(ct_a, ks, mode)]
                crib_dec = dec_std[CRIB_POS]  # (24,)
                # Vectorized crib score across all M structured alias maps
                scores = np.sum(all_allowed[:, crib_arange, crib_dec], axis=1)  # (M,)
                tested += n_maps
                top_m = int(np.argmax(scores))
                top_s = int(scores[top_m])
                if top_s >= best_kw[0]:
                    # Evaluate collapsed stats for all maps tied at top_s
                    for m_idx in np.where(scores == top_s)[0]:
                        am = alias_maps[int(m_idx)]
                        coll = am.collapse_lut[dec_std]
                        ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll)
                        cand = (top_s, ioc_c, ll_c, bg_c, f"{kw}/{alpha_name}/{mode}/{am.name}")
                        if (cand[0], cand[1]) > (best_kw[0], best_kw[1]):
                            best_kw = cand

                # Data-driven alias search (RARE_5, RARE_6K, RARE_12)
                for pool_name, pool in (("R5", RARE_5_IDX), ("R6K", RARE_6K_IDX), ("R12", RARE_12_IDX)):
                    sc_dd, mp_dd, coll_dd = optimal_data_driven_alias(dec_std, pool)
                    tested += 1
                    if sc_dd >= best_kw_dd[0]:
                        ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll_dd)
                        cand = (sc_dd, ioc_c, ll_c, bg_c, f"{kw}/{alpha_name}/{mode}/{pool_name}(m={len(mp_dd)})")
                        if (cand[0], cand[1]) > (best_kw_dd[0], best_kw_dd[1]):
                            best_kw_dd = cand

    # A2: Arbitrary Periodic Polyalphabetic p = 1..15 x 2 alphabets x 3 modes x all structured maps
    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        for mode in MODES:
            for p in range(1, 16):
                cur_best_p = best_per_by_p.get(p, (0, 0.0, -99.0, 0.0, ""))
                for am in alias_maps:
                    sc, key, coll = solve_periodic_for_alias_map(ct_a, a2s, mode, p, am)
                    tested += 1
                    if sc >= cur_best_p[0] or sc == 24:
                        ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll)
                        desc = f"p={p}/{alpha_name}/{mode}/{am.name}"
                        cand = (sc, ioc_c, ll_c, bg_c, desc)
                        if (cand[0], cand[1]) > (cur_best_p[0], cur_best_p[1]):
                            cur_best_p = cand
                        if (cand[0], cand[1]) > (best_per_overall[0], best_per_overall[1]):
                            best_per_overall = cand
                        if sc == 24 and ioc_c > best_per_24_ioc[0]:
                            best_per_24_ioc = (ioc_c, ll_c, bg_c, desc)
                best_per_by_p[p] = cur_best_p

    # A3: Arbitrary Periodic Polyalphabetic p = 1..10 x Optimal Data-Driven Alias Search
    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        for mode in MODES:
            for p in range(1, 11):
                for pool_name, pool in (("R5", RARE_5_IDX), ("R12", RARE_12_IDX)):
                    sc, mp, coll = solve_periodic_data_driven(ct_a, a2s, mode, p, pool)
                    tested += 1
                    ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll)
                    cand = (sc, ioc_c, ll_c, bg_c, f"p={p}/{alpha_name}/{mode}/{pool_name}(m={len(mp)})")
                    if (cand[0], cand[1]) > (best_dd_per[0], best_dd_per[1]):
                        best_dd_per = cand

    if verbose:
        print("=" * 72)
        print("PART A: Alias-Set Crib Satisfaction + Collapsed IoC (Keywords & p=1..15)")
        print("=" * 72)
        print(f"  Total configs tested : {tested:,}")
        print(f"  A1 Best Keyword (structured): {best_kw[0]}/24 | IoC={best_kw[1]:.4f} | LL={best_kw[2]:.3f} | BG={best_kw[3]:.3f} | {best_kw[4]}")
        print(f"  A1 Best Keyword (data-driv) : {best_kw_dd[0]}/24 | IoC={best_kw_dd[1]:.4f} | LL={best_kw_dd[2]:.3f} | BG={best_kw_dd[3]:.3f} | {best_kw_dd[4]}")
        print(f"  A2 Best Periodic (p=1..15)  : {best_per_overall[0]}/24 | IoC={best_per_overall[1]:.4f} | LL={best_per_overall[2]:.3f} | BG={best_per_overall[3]:.3f} | {best_per_overall[4]}")
        if best_per_24_ioc[0] > 0:
            print(f"  A2 Best 24/24 Collapsed IoC : IoC={best_per_24_ioc[0]:.4f} | LL={best_per_24_ioc[1]:.3f} | BG={best_per_24_ioc[2]:.3f} | {best_per_24_ioc[3]}")
        print("  A2 By period p=1..15 (best score / collapsed IoC / bigram_rate):")
        for p in range(1, 16):
            b = best_per_by_p[p]
            print(f"    p={p:2d}: {b[0]:2d}/24 | IoC={b[1]:.4f} | LL={b[2]:.3f} | BG={b[3]:.3f} | {b[4]}")
        print(f"  A3 Best Periodic Data-Driven (p=1..10): {best_dd_per[0]}/24 | IoC={best_dd_per[1]:.4f} | LL={best_dd_per[2]:.3f} | BG={best_dd_per[3]:.3f} | {best_dd_per[4]}\n")

    return {
        "tested": tested,
        "best_kw": best_kw,
        "best_kw_dd": best_kw_dd,
        "best_per_overall": best_per_overall,
        "best_per_24_ioc": best_per_24_ioc,
        "best_per_by_p": best_per_by_p,
        "best_dd_per": best_dd_per,
    }


# =============================================================================
# Part B: Key-Independent Homophonic Signature (Consistent <=2-to-1 on 24 Cribs)
# =============================================================================

def run_part_b(
    ct_text: str,
    col_perms: list[tuple[str, np.ndarray]],
    verbose: bool = True,
) -> dict:
    tested = 0
    best_b1 = (0, 0.0, 0, "")
    best_b1_24 = (0.0, 0, "")
    best_b2 = (0, 0.0, 0, "")
    best_b2_24 = (0.0, 0, "")
    best_b3 = (0, 0.0, 0, "")

    # B1: Kryptos Keyword Bank (75 keywords x 2 alphabets x 3 modes)
    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        for kw in KRYPTOS_KEYWORDS:
            kw_a = encode_arr(kw, alpha)
            ks = kw_a[np.arange(N) % len(kw)]
            for mode in MODES:
                dec_std = a2s[decrypt_in_alpha(ct_a, ks, mode)]
                sc, merges, ci_ioc, _ = homophonic_2to1_signature(dec_std)
                tested += 1
                desc = f"{kw}/{alpha_name}/{mode}"
                if (sc, ci_ioc) > (best_b1[0], best_b1[1]):
                    best_b1 = (sc, ci_ioc, merges, desc)
                if sc == 24 and ci_ioc > best_b1_24[0]:
                    best_b1_24 = (ci_ioc, merges, desc)

    # B2: Columnar w=2..6 (872 perms) x Core Keywords (24 keywords x 2 alphabets x 3 modes)
    # Precompute decrypted arrays for B2 (Trans-then-Sub: peel keyword first, then apply all 872 perms)
    perm_matrix = np.stack([p for _, p in col_perms], axis=0)  # (P, 97)
    perm_names = [nm for nm, _ in col_perms]
    n_perms = len(col_perms)

    diff_i, diff_j = np.where(CRIB_STD_IDX[:, None] < CRIB_STD_IDX[None, :])
    # (diff_i, diff_j) are all pairs among 24 crib positions that have DIFFERENT plaintext letters!
    # In a 24/24 disjoint mapping, ZERO such pairs can have the same decrypted letter!
    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        for kw in CORE_KEYWORDS:
            kw_a = encode_arr(kw, alpha)
            ks = kw_a[np.arange(N) % len(kw)]
            for mode in MODES:
                # Order 1: Trans-then-Sub (peel keyword first, then undo transposition)
                dec_std = a2s[decrypt_in_alpha(ct_a, ks, mode)]
                crib_mat = dec_std[perm_matrix[:, CRIB_POS]]  # (P, 24)
                collisions = np.sum(crib_mat[:, diff_i] == crib_mat[:, diff_j], axis=1)  # (P,)
                tested += n_perms
                # Check all perms with <= 1 collision (guaranteed to include all 24/24 and 23/24)
                min_coll = int(np.min(collisions))
                check_idxs = np.where(collisions <= max(1, min_coll))[0]
                for idx in check_idxs:
                    pt_cand = dec_std[perm_matrix[idx]]
                    sc, merges, ci_ioc, _ = homophonic_2to1_signature(pt_cand)
                    desc = f"T>S/{perm_names[idx]}/{kw}/{alpha_name}/{mode}"
                    if (sc, ci_ioc) > (best_b2[0], best_b2[1]):
                        best_b2 = (sc, ci_ioc, merges, desc)
                    if sc == 24 and ci_ioc > best_b2_24[0]:
                        best_b2_24 = (ci_ioc, merges, desc)

    # B3: Within-coset disjointness for w=2..6 columnar transpositions x periodic p=1..8
    # Notice: for Sub-then-Trans (undo transposition first, then peel periodic p=1..8),
    # within any residue class r mod p, two crib positions i, j with CRIB[i] != CRIB[j]
    # CANNOT have the same ciphertext letter (key-independent!).
    ct_std = encode_arr(ct_text, STD_ALPHABET)
    ct_perm_cribs = ct_std[perm_matrix[:, CRIB_POS]]  # (P, 24)
    b3_zero_coll_counts: dict[int, int] = {}
    for p in range(1, 9):
        # Pairs (i, j) in the SAME residue class mod p with DIFFERENT crib letters
        same_res = (CRIB_POS[:, None] % p) == (CRIB_POS[None, :] % p)
        diff_pt = CRIB_STD_IDX[:, None] < CRIB_STD_IDX[None, :]
        pi, pj = np.where(same_res & diff_pt)
        if len(pi) == 0:
            colls = np.zeros(n_perms, dtype=np.int32)
        else:
            colls = np.sum(ct_perm_cribs[:, pi] == ct_perm_cribs[:, pj], axis=1)
        tested += n_perms
        zero_idxs = np.where(colls == 0)[0]
        b3_zero_coll_counts[p] = int(len(zero_idxs))
        # For zero-collision candidates (up to 40 per period), test greedy periodic alignment
        # using RARE_5 data-driven solver on STD Vig to see if any collapses to high English IoC
        for idx in zero_idxs[:30]:
            untrans = ct_std[perm_matrix[idx]]
            sc, mp, coll = solve_periodic_data_driven(
                untrans, np.arange(26, dtype=np.int32), "vig", p, RARE_5_IDX, n_iters=3
            )
            ci_ioc = ioc_from_std_arr(coll)
            if (sc, ci_ioc) > (best_b3[0], best_b3[1]):
                best_b3 = (sc, ci_ioc, len(mp), f"p={p}/{perm_names[idx]}/STD/vig")

    if verbose:
        print("=" * 72)
        print("PART B: Key-Independent Homophonic Signature (<=2-to-1 on 24 Cribs)")
        print("=" * 72)
        print(f"  Total configs tested : {tested:,}")
        print(f"  B1 Best Keyword (75 kw)     : {best_b1[0]}/24 | collapsed IoC={best_b1[1]:.4f} (merges={best_b1[2]}) | {best_b1[3]}")
        if best_b1_24[0] > 0:
            print(f"  B1 Best 24/24 Collapsed IoC : IoC={best_b1_24[0]:.4f} (merges={best_b1_24[1]}) | {best_b1_24[2]}")
        print(f"  B2 Best Col(w=2..6) x 24 kw : {best_b2[0]}/24 | collapsed IoC={best_b2[1]:.4f} (merges={best_b2[2]}) | {best_b2[3]}")
        if best_b2_24[0] > 0:
            print(f"  B2 Best 24/24 Collapsed IoC : IoC={best_b2_24[0]:.4f} (merges={best_b2_24[1]}) | {best_b2_24[2]}")
        print(f"  B3 Within-coset zero-collision counts (out of {n_perms} perms) for p=1..8:")
        print("    " + ", ".join(f"p={p}:{b3_zero_coll_counts[p]}" for p in range(1, 9)))
        print(f"  B3 Best Col x p=1..8 (R5)   : {best_b3[0]}/24 | collapsed IoC={best_b3[1]:.4f} (merges={best_b3[2]}) | {best_b3[3]}\n")

    return {
        "tested": tested,
        "best_b1": best_b1,
        "best_b1_24": best_b1_24,
        "best_b2": best_b2,
        "best_b2_24": best_b2_24,
        "b3_zero_coll_counts": b3_zero_coll_counts,
        "best_b3": best_b3,
    }


# =============================================================================
# Part C: Transposition (w=2..6 Columnar + K3 Rotations) x Alias x Periodic
# =============================================================================

def run_part_c(
    ct_text: str,
    all_perms: list[tuple[str, np.ndarray]],
    verbose: bool = True,
) -> dict:
    tested = 0
    best_c1 = (0, 0.0, -99.0, 0.0, "")
    best_c2 = (0, 0.0, -99.0, 0.0, "")
    best_c2_24 = (0.0, -99.0, 0.0, "")

    # Canonical alias maps for Part C (fast & representative)
    c_maps = [
        make_alias_map("5a_XZQJV->ETAOI", dict(zip("XZQJV", "ETAOI"))),
        make_alias_map("5a_JQXZV->ETAOI", dict(zip("JQXZV", "ETAOI"))),
        make_alias_map("6a_XZQJVW->ETAOIN", dict(zip("XZQJVW", "ETAOIN"))),
        make_alias_map("6a_XZQJVK->ETAOIN", dict(zip("XZQJVK", "ETAOIN"))),
        make_alias_map("8a_XZQJVWYF->ETAOINSR", dict(zip("XZQJVWYF", "ETAOINSR"))),
        make_alias_map("KRY_UVWXZ->ETAOI", dict(zip("UVWXZ", "ETAOI"))),
    ]

    perm_matrix = np.stack([p for _, p in all_perms], axis=0)  # (P, 97)
    perm_names = [nm for nm, _ in all_perms]
    n_perms = len(all_perms)

    # C1: Transpositions x Core Keywords (24 kw x 2 alphabets x 3 modes) x 6 canonical alias maps
    # Vectorized over all P transpositions at once!
    c_allowed = np.stack([am.allowed_mask for am in c_maps], axis=0)  # (M, 24, 26)
    crib_arange = np.arange(len(CRIB_POS), dtype=np.int32)

    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        # Pre-transpose CT for Sub-then-Trans
        ct_trans_a = ct_a[perm_matrix]  # (P, 97)
        for kw in CORE_KEYWORDS:
            kw_a = encode_arr(kw, alpha)
            ks = kw_a[np.arange(N) % len(kw)]
            for mode in MODES:
                # Order 1: Trans-then-Sub (peel kw first, then apply perm)
                dec_std = a2s[decrypt_in_alpha(ct_a, ks, mode)]
                crib_mat = dec_std[perm_matrix[:, CRIB_POS]]  # (P, 24)
                # Score against each of M alias maps
                for m_idx, am in enumerate(c_maps):
                    sc_vec = np.sum(am.allowed_mask[crib_arange[None, :], crib_mat], axis=1)
                    tested += n_perms
                    top_p = int(np.argmax(sc_vec))
                    top_s = int(sc_vec[top_p])
                    if top_s >= best_c1[0]:
                        pt_cand = dec_std[perm_matrix[top_p]]
                        coll = am.collapse_lut[pt_cand]
                        ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll)
                        cand = (top_s, ioc_c, ll_c, bg_c, f"T>S/{perm_names[top_p]}/{kw}/{alpha_name}/{mode}/{am.name}")
                        if (cand[0], cand[1]) > (best_c1[0], best_c1[1]):
                            best_c1 = cand

                # Order 2: Sub-then-Trans (apply perm first, then peel kw at CRIB_POS)
                dec_crib_a = decrypt_in_alpha(ct_trans_a[:, CRIB_POS], ks[CRIB_POS][None, :], mode)
                dec_crib_std = a2s[dec_crib_a]  # (P, 24)
                for m_idx, am in enumerate(c_maps):
                    sc_vec = np.sum(am.allowed_mask[crib_arange[None, :], dec_crib_std], axis=1)
                    tested += n_perms
                    top_p = int(np.argmax(sc_vec))
                    top_s = int(sc_vec[top_p])
                    if top_s >= best_c1[0]:
                        pt_cand = a2s[decrypt_in_alpha(ct_trans_a[top_p], ks, mode)]
                        coll = am.collapse_lut[pt_cand]
                        ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll)
                        cand = (top_s, ioc_c, ll_c, bg_c, f"S>T/{perm_names[top_p]}/{kw}/{alpha_name}/{mode}/{am.name}")
                        if (cand[0], cand[1]) > (best_c1[0], best_c1[1]):
                            best_c1 = cand

    # C2: Transpositions (~950) x Arbitrary Periodic p = 1..8 x 2 alphabets x 3 modes x 4 canonical maps
    # Super-fast vectorized batch solver across all P transpositions at once!
    c2_maps = c_maps[:4]  # 5a_XZQJV, 5a_JQXZV, 6a_XZQJVW, 6a_XZQJVK
    shifts = np.arange(26, dtype=np.int32)[None, :, None]  # (1, 26, 1)

    for alpha_name, alpha in ALPHABETS.items():
        ct_a = encode_arr(ct_text, alpha)
        a2s = alphabet_to_std_lut(alpha)
        ct_trans_cribs = ct_a[perm_matrix[:, CRIB_POS]]  # (P, 24)

        for mode in MODES:
            for p in range(1, 9):
                crib_res = CRIB_POS % p
                # Pre-split crib indices by residue r
                res_groups = [np.where(crib_res == r)[0] for r in range(p)]
                for am in c2_maps:
                    # Accumulate max score across residues for all P perms simultaneously
                    total_scores = np.zeros(n_perms, dtype=np.int32)
                    for r in range(p):
                        j_in_r = res_groups[r]
                        if len(j_in_r) == 0:
                            continue
                        c_sub = ct_trans_cribs[:, None, j_in_r]  # (P, 1, m)
                        if mode == "vig":
                            dec_a = (c_sub - shifts) % 26
                        elif mode == "beau":
                            dec_a = (shifts - c_sub) % 26
                        else:
                            dec_a = (c_sub + shifts) % 26
                        dec_s = a2s[dec_a]  # (P, 26, m)
                        hits = am.allowed_mask[j_in_r[None, None, :], dec_s]  # (P, 26, m)
                        total_scores += np.max(np.sum(hits, axis=2), axis=1)  # (P,)
                    tested += n_perms

                    max_s = int(np.max(total_scores))
                    if max_s >= best_c2[0] or max_s >= 22:
                        thresh = 22 if max_s >= 22 else max_s
                        cand_ps = np.where(total_scores >= thresh)[0]
                        for pidx in cand_ps[:20]:
                            untrans_a = ct_a[perm_matrix[pidx]]
                            sc, _, coll = solve_periodic_for_alias_map(untrans_a, a2s, mode, p, am)
                            ioc_c, ll_c, _, bg_c = stats_from_std_arr(coll)
                            desc = f"S>T/{perm_names[pidx]}/p={p}/{alpha_name}/{mode}/{am.name}"
                            cand = (sc, ioc_c, ll_c, bg_c, desc)
                            if (cand[0], cand[1]) > (best_c2[0], best_c2[1]):
                                best_c2 = cand
                            if sc == 24 and ioc_c > best_c2_24[0]:
                                best_c2_24 = (ioc_c, ll_c, bg_c, desc)

    if verbose:
        print("=" * 72)
        print(f"PART C: Transposition ({n_perms} perms: Col w=2..6 + K3 Rot) x Alias x Periodic")
        print("=" * 72)
        print(f"  Total configs tested : {tested:,}")
        print(f"  C1 Best Trans x 24 kw       : {best_c1[0]}/24 | IoC={best_c1[1]:.4f} | LL={best_c1[2]:.3f} | BG={best_c1[3]:.3f} | {best_c1[4]}")
        print(f"  C2 Best Trans x p=1..8      : {best_c2[0]}/24 | IoC={best_c2[1]:.4f} | LL={best_c2[2]:.3f} | BG={best_c2[3]:.3f} | {best_c2[4]}")
        if best_c2_24[0] > 0:
            print(f"  C2 Best 24/24 Collapsed IoC : IoC={best_c2_24[0]:.4f} | LL={best_c2_24[1]:.3f} | BG={best_c2_24[2]:.3f} | {best_c2_24[3]}\n")
        else:
            print("  C2 Best 24/24 Collapsed IoC : none\n")

    return {
        "tested": tested,
        "best_c1": best_c1,
        "best_c2": best_c2,
        "best_c2_24": best_c2_24,
    }


# =============================================================================
# 4. Monte Carlo Null Baseline
# =============================================================================

def run_null_baseline(
    alias_maps: list[AliasMap],
    col_perms: list[tuple[str, np.ndarray]],
    n_trials: int = 8,
) -> dict:
    """Run the same search statistics on random uniform 97-char ciphertexts to calibrate
    expected null scores and null collapsed IoCs.
    """
    rng = np.random.default_rng(2026086)
    null_a1_scores, null_a1_iocs = [], []
    null_a2_all_scores, null_a2_all_iocs = [], []
    null_a2_p10_scores, null_a2_p10_iocs = [], []
    null_a2_p15_iocs = []
    null_b1_scores, null_b1_iocs = [], []
    null_b2_scores, null_b2_iocs = [], []
    null_c2_scores, null_c2_iocs = [], []

    # Subset of maps for fast null calibration (representative 5/6/8/12-alias)
    rep_maps = [am for am in alias_maps if am.name in (
        "5a_XZQJV->ETAOI", "5a_JQXZV->ETAOI", "6a_XZQJVW->ETAOIN",
        "6a_XZQJVK->ETAOIN", "8a_XZQJVWYF->ETAOINSR", "12a_freq_XZQJVWYFMPGU->ETAOINSRHLDC",
    )]

    for _ in range(n_trials):
        rand_idx = rng.integers(0, 26, size=N)
        rand_ct = "".join(STD_ALPHABET[int(x)] for x in rand_idx)

        # A null
        res_a = run_part_a(rand_ct, rep_maps, verbose=False)
        null_a1_scores.append(res_a["best_kw"][0])
        null_a1_iocs.append(res_a["best_kw"][1])
        null_a2_all_scores.append(res_a["best_per_overall"][0])
        null_a2_all_iocs.append(res_a["best_per_overall"][1])
        null_a2_p10_scores.append(res_a["best_per_by_p"][10][0])
        null_a2_p10_iocs.append(res_a["best_per_by_p"][10][1])
        null_a2_p15_iocs.append(res_a["best_per_by_p"][15][1])

        # B null (full B1 + B2 on 200 perms)
        res_b = run_part_b(rand_ct, col_perms[:200], verbose=False)
        null_b1_scores.append(res_b["best_b1"][0])
        null_b1_iocs.append(res_b["best_b1"][1])
        null_b2_scores.append(res_b["best_b2"][0])
        null_b2_iocs.append(res_b["best_b2"][1])

        # C2 null (columnar w=2..6 x p=1..8 x 4 canonical maps)
        res_c = run_part_c(rand_ct, col_perms[:200], verbose=False)
        null_c2_scores.append(res_c["best_c2"][0])
        null_c2_iocs.append(res_c["best_c2"][1])

    print("=" * 72)
    print(f"NULL BASELINE ({n_trials} random uniform 97-char ciphertexts)")
    print("=" * 72)
    print(f"  Analytical uniform collapsed IoC: 0-alias=0.0385, 5-alias=0.0533, 6-alias=0.0562, 8-alias=0.0621, 12-alias=0.0740")
    print(f"  Null A1 Keyword (rep maps)  : mean score={np.mean(null_a1_scores):.1f}/24 (max {max(null_a1_scores)}), mean IoC={np.mean(null_a1_iocs):.4f}")
    print(f"  Null A2 Periodic p=1..15    : mean score={np.mean(null_a2_all_scores):.1f}/24 (max {max(null_a2_all_scores)}), mean IoC={np.mean(null_a2_all_iocs):.4f}")
    print(f"  Null A2 Periodic p=10       : mean score={np.mean(null_a2_p10_scores):.1f}/24 (max {max(null_a2_p10_scores)}), mean IoC={np.mean(null_a2_p10_iocs):.4f}")
    print(f"  Null A2 Periodic p=15       : mean IoC={np.mean(null_a2_p15_iocs):.4f} (max {max(null_a2_p15_iocs):.4f})")
    print(f"  Null B1 Keyword 2-to-1 sig  : mean score={np.mean(null_b1_scores):.1f}/24 (max {max(null_b1_scores)}), mean IoC={np.mean(null_b1_iocs):.4f}")
    print(f"  Null B2 Col x 24kw (200p)   : mean score={np.mean(null_b2_scores):.1f}/24 (max {max(null_b2_scores)}), mean IoC={np.mean(null_b2_iocs):.4f}")
    print(f"  Null C2 Col x p=1..8 (200p) : mean score={np.mean(null_c2_scores):.1f}/24 (max {max(null_c2_scores)}), mean IoC={np.mean(null_c2_iocs):.4f}\n")

    return {
        "null_a1_score_mean": float(np.mean(null_a1_scores)),
        "null_a2_p10_score_mean": float(np.mean(null_a2_p10_scores)),
        "null_a2_p10_ioc_mean": float(np.mean(null_a2_p10_iocs)),
        "null_a2_p15_ioc_mean": float(np.mean(null_a2_p15_iocs)),
        "null_b1_score_mean": float(np.mean(null_b1_scores)),
        "null_b1_ioc_mean": float(np.mean(null_b1_iocs)),
        "null_c2_score_mean": float(np.mean(null_c2_scores)),
        "null_c2_ioc_mean": float(np.mean(null_c2_iocs)),
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"Experiment H86: 26-Letter Homophonic Alias Masking x Polyalphabetic & Transposition")
    print(f"K4 CT ({N} chars), raw IoC = {index_of_coincidence(K4_CIPHERTEXT):.4f}\n")

    alias_maps = build_structured_alias_maps()
    print(f"Built {len(alias_maps)} structured alias maps (incl. all 120 JQXZV->ETAOI bijections).")

    col_perms = generate_columnar_perms(N, (2, 3, 4, 5, 6))
    k3_perms = generate_k3_rotation_perms(N)
    all_perms = col_perms + k3_perms
    print(f"Built {len(col_perms)} columnar (w=2..6) + {len(k3_perms)} K3-rotation = {len(all_perms)} transpositions.\n")

    ok = run_synthetic_selftest(alias_maps)
    assert ok, "Synthetic self-test failed!"

    res_a = run_part_a(K4_CIPHERTEXT, alias_maps, verbose=True)
    res_b = run_part_b(K4_CIPHERTEXT, col_perms, verbose=True)
    res_c = run_part_c(K4_CIPHERTEXT, all_perms, verbose=True)
    null_res = run_null_baseline(alias_maps, col_perms, n_trials=6)

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    elapsed = time.perf_counter() - t0
    print("=" * 72)
    print(f"SUMMARY: total_tested = {total_tested:,} | elapsed = {elapsed:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
