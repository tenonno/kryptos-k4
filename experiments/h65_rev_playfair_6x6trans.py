"""Experiment H65: Reverse-Order Inner-Polyalphabetic -> Outer-6x6 Playfair/Four-Square
and Transposition x 6x6 Playfair / 6x6 Four-Square.

Closes two concrete polygraphic 2-stage gaps for Kryptos K4:

  Part A — Reverse Order:
      Inner Periodic Vigenere / Beaufort / Variant (p = 1..15, STD & KRYPTOS)
      -> Outer 6x6 Playfair / 6x6 Four-Square (STD, KRYPTOS, + 25 Kryptos keywords,
         offsets 0 & 1)
    * Undo outer 6x6 Playfair (27 x 2 = 54) and 6x6 Four-Square (2 bases x 27 x 27 x 2 = 2,916).
    * Analytically check whether the intermediate text matches ANY periodic polyalphabetic
      key (p = 1..15, STD/KRYPTOS x Vig/Beau/Var) across all 24 cribs.
    * Also notes the unconditional arbitrary-Playfair no-doubled-CT proof on K4 CT.

  Part B — Transposition x 6x6 Playfair / 6x6 Four-Square:
    * Transpositions (all deduplicated 97-char permutations, both forward & inverse):
        - Columnar w = 2..6: all 872 column orders (fwd & inv)
        - Columnar Kryptos keywords w = 7..14 (fwd & inv)
        - K3-style matrix rotations: N in {96, 98, 99, 100} single & double 90-deg
          CW/CCW rotations with start/end/split padding (fwd & inv)
    * Both composition orders:
        - 6x6Play -> Trans  &  Trans -> 6x6Play
        - 6x6FourSq -> Trans  &  Trans -> 6x6FourSq
    * Fast arbitrary-Playfair invariant filter first:
        (1) no-doubled-CT digraph across all 48 digraphs,
        (2) no-fixed-letter across all 24 cribs,
        (3) digraph bijection + reversal + no-swap on complete crib digraphs.
    * Exact vectorized / bitmask-factored evaluation of all 27 keyed 6x6 Playfair squares
      and all 2,916 keyed 6x6 Four-Square configurations across all transpositions.

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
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
    vigenere_encrypt,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS: list[int] = sorted(CRIB_CHARS.keys())
assert len(CRIB_POS) == 24
CRIB_POS_ARR = np.array(CRIB_POS, dtype=np.int32)
CRIB_PT_CHARS: list[str] = [CRIB_CHARS[i] for i in CRIB_POS]

DIGITS = "0123456789"
ALPHA36 = STD_ALPHABET + DIGITS
CHAR_TO_36: dict[str, int] = {ch: i for i, ch in enumerate(ALPHA36)}
CRIB_PT_36 = np.array([CHAR_TO_36[ch] for ch in CRIB_PT_CHARS], dtype=np.uint8)
CT_36 = np.array([CHAR_TO_36[ch] for ch in K4_CIPHERTEXT], dtype=np.uint8)

# 27 distinct 6x6 squares: STD, KRYPTOS, + 25 Kryptos keywords
SQUARE_KEYWORDS: list[tuple[str, str]] = [
    ("STD", ""),
    ("KRYPTOS", "KRYPTOS"),
    ("PALIMPSEST", "PALIMPSEST"),
    ("ABSCISSA", "ABSCISSA"),
    ("BERLINCLOCK", "BERLINCLOCK"),
    ("EASTNORTHEAST", "EASTNORTHEAST"),
    ("SHADOW", "SHADOW"),
    ("IQLUSION", "IQLUSION"),
    ("DESPARATLY", "DESPARATLY"),
    ("ANTIPODES", "ANTIPODES"),
    ("SANBORN", "SANBORN"),
    ("SCHEIDT", "SCHEIDT"),
    ("LANGLEY", "LANGLEY"),
    ("WELTZEITUHR", "WELTZEITUHR"),
    ("INTERPRETATU", "INTERPRETATU"),
    ("UNDERGRUUND", "UNDERGRUUND"),
    ("VIRTUALLY", "VIRTUALLY"),
    ("INVISIBLE", "INVISIBLE"),
    ("LUCID", "LUCID"),
    ("MEMORY", "MEMORY"),
    ("LAYERTWO", "LAYERTWO"),
    ("IDBYROWS", "IDBYROWS"),
    ("COMPASS", "COMPASS"),
    ("MAGNETIC", "MAGNETIC"),
    ("LODESTONE", "LODESTONE"),
    ("MERIDIAN", "MERIDIAN"),
    ("TUTANKHAMUN", "TUTANKHAMUN"),
]

# Kryptos / historical keywords of length 7..14 for columnar transposition
KRYPTOS_KEYWORDS_7_14: list[str] = [
    "KRYPTOS", "SANBORN", "SCHEIDT", "LANGLEY", "COMPASS", "CENTRAL",
    "SCULPTURE", "ABSCISSA", "LAYERTWO", "IQLUSION", "ILLUSION", "MAGNETIC",
    "IDBYROWS", "MERIDIAN", "LATITUDE", "LONGITUDE", "INVISIBLE", "VIRTUALLY",
    "LODESTONE", "EDSCHEIDT", "WONDERFUL", "WHIRLPOOL", "NORTHWEST", "SOUTHEAST",
    "SOUTHWEST", "NORTHEAST", "PALIMPSEST", "DESPARATLY", "JIMSANBORN", "BERLINWALL",
    "CLOCKTOWER", "BERLINCLOCK", "WELTZEITUHR", "UNDERGRUUND", "COORDINATES",
    "TUTANKHAMUN", "INTERPRETATU", "SHADOWFORCES", "INTELLIGENCE", "HOWARDCARTER",
    "EASTNORTHEAST", "MENGENLEHREUHR", "ALEXANDERPLATZ", "SUBTLESHADING",
    "ABSENCEOFLIGHT", "LUCIDMEMORY", "DARKNESS", "POSITION", "UNKNOWN",
    "VIRGINIA", "CHAMBER", "QUAGMIRE", "VIGENERE", "BEAUFORT", "ANTIPODES",
]

# Precomputed 12-bit popcount table for fast 24-bit popcount in NumPy
POP12 = np.array([bin(i).count("1") for i in range(4096)], dtype=np.uint8)


# =============================================================================
# 6x6 Square, Playfair & Four-Square Primitives
# =============================================================================

def make_6x6_square(keyword: str) -> str:
    """Build 36-char 6x6 square: keyed A-Z followed by 0-9."""
    alpha26 = make_keyed_alphabet(keyword) if keyword else STD_ALPHABET
    sq = alpha26 + DIGITS
    assert len(sq) == 36 and len(set(sq)) == 36
    return sq


def build_squares() -> tuple[list[str], list[str], list[dict[str, tuple[int, int]]]]:
    names: list[str] = []
    sqs: list[str] = []
    positions: list[dict[str, tuple[int, int]]] = []
    for name, kw in SQUARE_KEYWORDS:
        sq = make_6x6_square(kw)
        names.append(name)
        sqs.append(sq)
        positions.append({ch: (i // 6, i % 6) for i, ch in enumerate(sq)})
    assert len(sqs) == 27 and len(set(sqs)) == 27, "All 27 6x6 squares must be distinct"
    return names, sqs, positions


def encrypt_playfair_6x6(
    pt: str, sq: str, pos: dict[str, tuple[int, int]], off: int
) -> str:
    """6x6 Playfair encryption (digraphs at i = off, off+2, ...; leftover char unchanged).
    Note: If a == b (relaxed mode), same-row shift applies to both characters.
    """
    out = list(pt)
    for i in range(off, len(pt) - 1, 2):
        r1, c1 = pos[pt[i]]
        r2, c2 = pos[pt[i + 1]]
        if r1 == r2:
            out[i] = sq[r1 * 6 + (c1 + 1) % 6]
            out[i + 1] = sq[r2 * 6 + (c2 + 1) % 6]
        elif c1 == c2:
            out[i] = sq[((r1 + 1) % 6) * 6 + c1]
            out[i + 1] = sq[((r2 + 1) % 6) * 6 + c2]
        else:
            out[i] = sq[r1 * 6 + c2]
            out[i + 1] = sq[r2 * 6 + c1]
    return "".join(out)


def decrypt_playfair_6x6(
    ct: str, sq: str, pos: dict[str, tuple[int, int]], off: int
) -> str:
    """6x6 Playfair decryption (exact inverse of encrypt_playfair_6x6)."""
    out = list(ct)
    for i in range(off, len(ct) - 1, 2):
        r1, c1 = pos[ct[i]]
        r2, c2 = pos[ct[i + 1]]
        if r1 == r2:
            out[i] = sq[r1 * 6 + (c1 - 1) % 6]
            out[i + 1] = sq[r2 * 6 + (c2 - 1) % 6]
        elif c1 == c2:
            out[i] = sq[((r1 - 1) % 6) * 6 + c1]
            out[i + 1] = sq[((r2 - 1) % 6) * 6 + c2]
        else:
            out[i] = sq[r1 * 6 + c2]
            out[i + 1] = sq[r2 * 6 + c1]
    return "".join(out)


def encrypt_four_square_6x6(
    pt: str,
    base_pos: dict[str, tuple[int, int]],
    tr_sq: str,
    bl_sq: str,
    off: int,
) -> str:
    """6x6 Four-Square encryption: p1=(r1,c1), p2=(r2,c2) in base -> c1=TR[r1,c2], c2=BL[r2,c1]."""
    out = list(pt)
    for i in range(off, len(pt) - 1, 2):
        r1, c1 = base_pos[pt[i]]
        r2, c2 = base_pos[pt[i + 1]]
        out[i] = tr_sq[r1 * 6 + c2]
        out[i + 1] = bl_sq[r2 * 6 + c1]
    return "".join(out)


def decrypt_four_square_6x6(
    ct: str,
    base_sq: str,
    tr_pos: dict[str, tuple[int, int]],
    bl_pos: dict[str, tuple[int, int]],
    off: int,
) -> str:
    """6x6 Four-Square decryption: c1=(r1,c2) in TR, c2=(r2,c1) in BL -> p1=base[r1,c1], p2=base[r2,c2]."""
    out = list(ct)
    for i in range(off, len(ct) - 1, 2):
        r1, c2 = tr_pos[ct[i]]
        r2, c1 = bl_pos[ct[i + 1]]
        out[i] = base_sq[r1 * 6 + c1]
        out[i + 1] = base_sq[r2 * 6 + c2]
    return "".join(out)


def _ioc_alpha(text: str) -> float:
    letters = "".join(ch for ch in text if "A" <= ch <= "Z")
    return index_of_coincidence(letters) if len(letters) >= 2 else 0.0


# =============================================================================
# Transposition Generators (Columnar w=2..6, Kryptos w=7..14, K3 Rotations)
# =============================================================================

def _invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for dst, src in enumerate(p):
        inv[src] = dst
    return tuple(inv)


def _columnar_perm(col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    w = len(col_order)
    out: list[int] = []
    for c in col_order:
        out.extend(range(c, n, w))
    assert len(out) == n
    return tuple(out)


def _keyword_col_order(kw: str) -> tuple[int, ...]:
    return tuple(sorted(range(len(kw)), key=lambda i: (kw[i], i)))


def _factor_pairs(n: int) -> list[tuple[int, int]]:
    return [(r, n // r) for r in range(2, n) if n % r == 0]


def _rot_perm(rows: int, cols: int, cw: bool) -> list[int]:
    out: list[int] = []
    if cw:
        for c in range(cols):
            for r in range(rows):
                out.append((rows - 1 - r) * cols + c)
    else:
        for c in range(cols):
            for r in range(rows):
                out.append(r * cols + (cols - 1 - c))
    return out


def _compose(p2: list[int], p1: list[int]) -> list[int]:
    return [p1[idx] for idx in p2]


def _apply_to_97(perm_n: list[int], n: int, pad_start: int) -> tuple[int, ...]:
    if n == 96:
        if pad_start == 1:
            return (0,) + tuple(idx + 1 for idx in perm_n)
        return tuple(perm_n) + (96,)
    k_end = (n - 97) - pad_start
    arr = [-1] * pad_start + list(range(97)) + [-1] * k_end
    rotated = [arr[idx] for idx in perm_n]
    stripped = tuple(x for x in rotated if x != -1)
    assert len(stripped) == 97
    return stripped


def generate_all_transpositions() -> tuple[list[tuple[int, ...]], list[str], dict[str, int]]:
    """Generate all deduplicated 97-char permutations (each with its inverse):
      - Columnar w=2..6 (all 872 column orders, fwd & inv)
      - Columnar Kryptos keywords w=7..14 (fwd & inv)
      - K3-style single & double 90-deg matrix rotations for N in {96,98,99,100} (fwd & inv)
    """
    seen: dict[tuple[int, ...], int] = {}
    perms: list[tuple[int, ...]] = []
    labels: list[str] = []
    counts = {"col_2_6": 0, "col_kw_7_14": 0, "k3_rot": 0}

    def add(p: tuple[int, ...], label: str, bucket: str) -> None:
        if p not in seen:
            seen[p] = len(perms)
            perms.append(p)
            labels.append(label)
            counts[bucket] += 1
        inv = _invert_perm(p)
        if inv not in seen:
            seen[inv] = len(perms)
            perms.append(inv)
            labels.append(label + ":inv")
            counts[bucket] += 1

    # 1. Columnar w=2..6 (all 872 orders)
    for w in range(2, 7):
        for col_order in permutations(range(w)):
            add(_columnar_perm(col_order), f"col(w={w},{col_order})", "col_2_6")

    # 2. Kryptos keywords w=7..14
    for kw in KRYPTOS_KEYWORDS_7_14:
        assert 7 <= len(kw) <= 14
        col_order = _keyword_col_order(kw)
        add(_columnar_perm(col_order), f"col_kw({kw})", "col_kw_7_14")

    # 3. K3 rotations N in {96, 98, 99, 100}
    add(tuple(range(97)), "k3_rot(id)", "k3_rot")
    for n in (96, 98, 99, 100):
        fps = _factor_pairs(n)
        singles = [
            (_rot_perm(r, c, cw), f"{r}x{c}{'_CW' if cw else '_CCW'}")
            for (r, c) in fps
            for cw in (True, False)
        ]
        pad_starts = [0, 1] if n == 96 else list(range(n - 97 + 1))
        for p1, n1 in singles:
            for ps in pad_starts:
                add(_apply_to_97(p1, n, ps), f"k3_1(N={n},{n1},ps={ps})", "k3_rot")
        for p1, n1 in singles:
            for p2, n2 in singles:
                comp = _compose(p2, p1)
                for ps in pad_starts:
                    add(_apply_to_97(comp, n, ps), f"k3_2(N={n},{n1}+{n2},ps={ps})", "k3_rot")

    counts["total_unique"] = len(perms)
    return perms, labels, counts


# =============================================================================
# Part A: Inner Periodic Vig/Beau/Var (p=1..15) -> Outer 6x6 Playfair / Four-Square
# =============================================================================

# Precompute residue groupings of the 24 crib indices for p = 1..15
RESIDUE_GROUPS: dict[int, list[list[int]]] = {}
for _p in range(1, 16):
    _groups: dict[int, list[int]] = {}
    for _ci, _pos in enumerate(CRIB_POS):
        _groups.setdefault(_pos % _p, []).append(_ci)
    RESIDUE_GROUPS[_p] = list(_groups.values())


def _best_periodic_score_for_intermediate(
    m_text: str,
    alpha: str,
    alpha_idx: dict[str, int],
    pt_vals: list[int],
) -> tuple[int, int, str, list[int]]:
    """Analytically find the max crib match (out of 24) over all p=1..15 and
    modes (vigenere, beaufort; note variant == vigenere with negated key).
    Returns (best_score, best_p, best_mode, best_key_vals).
    """
    m_vals = [alpha_idx.get(m_text[pos], -1) for pos in CRIB_POS]
    best_score = -1
    best_p = 1
    best_mode = "vigenere"
    best_key: list[int] = [0]

    for mode in ("vigenere", "beaufort"):
        if mode == "vigenere":
            req = [((mv - pv) % 26) if mv >= 0 else -1 for mv, pv in zip(m_vals, pt_vals)]
        else:
            req = [((mv + pv) % 26) if mv >= 0 else -1 for mv, pv in zip(m_vals, pt_vals)]

        for p in range(1, 16):
            score = 0
            for grp in RESIDUE_GROUPS[p]:
                if len(grp) == 1:
                    if req[grp[0]] >= 0:
                        score += 1
                else:
                    # Small group (size <= 4 for p >= 6, <= 24 for p=1)
                    counts: dict[int, int] = {}
                    mx = 0
                    for ci in grp:
                        kv = req[ci]
                        if kv >= 0:
                            c = counts.get(kv, 0) + 1
                            counts[kv] = c
                            if c > mx:
                                mx = c
                    score += mx

            if score > best_score:
                best_score = score
                best_p = p
                best_mode = mode
                # Reconstruct best key for this (p, mode)
                key_arr = [0] * p
                for r in range(p):
                    c_r: dict[int, int] = {}
                    best_k, best_c = 0, 0
                    for ci, pos in enumerate(CRIB_POS):
                        if pos % p == r and req[ci] >= 0:
                            kv = req[ci]
                            cnt = c_r.get(kv, 0) + 1
                            c_r[kv] = cnt
                            if cnt > best_c:
                                best_c = cnt
                                best_k = kv
                    key_arr[r] = best_k
                best_key = key_arr

    return best_score, best_p, best_mode, best_key


def _decrypt_periodic(m_text: str, alpha: str, alpha_idx: dict[str, int], mode: str, key_vals: list[int]) -> str:
    p = len(key_vals)
    out: list[str] = []
    for i, ch in enumerate(m_text):
        mv = alpha_idx.get(ch, -1)
        if mv < 0:
            out.append(ch)
        elif mode == "vigenere":
            out.append(alpha[(mv - key_vals[i % p]) % 26])
        else:
            out.append(alpha[(key_vals[i % p] - mv) % 26])
    return "".join(out)


def run_part_a(
    sq_names: list[str],
    sqs: list[str],
    sq_pos: list[dict[str, tuple[int, int]]],
    ct: str = K4_CIPHERTEXT,
) -> dict:
    t0 = time.perf_counter()

    alphas = [
        ("STD", STD_ALPHABET, {c: i for i, c in enumerate(STD_ALPHABET)}),
        ("KRYPTOS", KRYPTOS_ALPHABET, {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}),
    ]
    pt_vals_by_alpha = {
        aname: [aidx[ch] for ch in CRIB_PT_CHARS]
        for aname, _, aidx in alphas
    }

    # Check K4 CT doubled digraphs (unconditional proof for standard no-doubled-CT Outer Playfair)
    doubled_off0 = [(i, ct[i:i + 2]) for i in range(0, len(ct) - 1, 2) if ct[i] == ct[i + 1]]
    doubled_off1 = [(i, ct[i:i + 2]) for i in range(1, len(ct) - 1, 2) if ct[i] == ct[i + 1]]

    tested_outer = 0
    tested_configs = 0  # outer x 2 alphas x 3 modes (Vig/Beau/Var) x 15 periods
    best_crib = -1
    best_ioc = 0.0
    best_info: dict = {}
    hits_24: list[dict] = []

    def eval_intermediate(m_text: str, outer_desc: str) -> None:
        nonlocal tested_outer, tested_configs, best_crib, best_ioc, best_info
        tested_outer += 1
        # 2 alphabets x 3 modes (Vig, Beau, Var) x 15 periods = 90 analytical families per outer
        tested_configs += 2 * 3 * 15
        for aname, alpha, aidx in alphas:
            score, bp, bmode, bkey = _best_periodic_score_for_intermediate(
                m_text, alpha, aidx, pt_vals_by_alpha[aname]
            )
            if score >= best_crib:
                pt = _decrypt_periodic(m_text, alpha, aidx, bmode, bkey)
                ioc = _ioc_alpha(pt)
                if score > best_crib or (score == best_crib and ioc > best_ioc):
                    best_crib = score
                    best_ioc = ioc
                    best_info = {
                        "outer": outer_desc,
                        "alpha": aname,
                        "mode": bmode,
                        "period": bp,
                        "key": "".join(alpha[k] for k in bkey),
                        "crib": score,
                        "ioc": ioc,
                        "pt": pt,
                        "m_digits": sum(1 for c in m_text if c.isdigit()),
                    }
            if score == 24:
                pt = _decrypt_periodic(m_text, alpha, aidx, bmode, bkey)
                hits_24.append({
                    "outer": outer_desc,
                    "alpha": aname,
                    "mode": bmode,
                    "period": bp,
                    "key": "".join(alpha[k] for k in bkey),
                    "ioc": _ioc_alpha(pt),
                    "pt": pt,
                })

    # 1. Outer 6x6 Playfair (relaxed mode; standard no-doubled-CT is already impossible)
    for idx_sq in range(len(sqs)):
        for off in (0, 1):
            m_text = decrypt_playfair_6x6(ct, sqs[idx_sq], sq_pos[idx_sq], off)
            eval_intermediate(m_text, f"6x6Play({sq_names[idx_sq]},off={off})")

    # 2. Outer 6x6 Four-Square (base in {STD, KRYPTOS}, 27 TR x 27 BL x 2 offsets)
    base_indices = [0, 1]  # STD, KRYPTOS
    for bi in base_indices:
        b_name = sq_names[bi]
        b_sq = sqs[bi]
        for ti in range(len(sqs)):
            tr_p = sq_pos[ti]
            for li in range(len(sqs)):
                bl_p = sq_pos[li]
                for off in (0, 1):
                    m_text = decrypt_four_square_6x6(ct, b_sq, tr_p, bl_p, off)
                    eval_intermediate(
                        m_text,
                        f"6x6FourSq(base={b_name},TR={sq_names[ti]},BL={sq_names[li]},off={off})",
                    )

    elapsed = time.perf_counter() - t0
    return {
        "doubled_ct_off0": doubled_off0,
        "doubled_ct_off1": doubled_off1,
        "tested_outer": tested_outer,
        "tested_configs": tested_configs,
        "best_crib": best_crib,
        "best_ioc": best_ioc,
        "best_info": best_info,
        "hits_24": hits_24,
        "elapsed": elapsed,
    }


# =============================================================================
# Part B: Transposition x 6x6 Playfair / 6x6 Four-Square
# =============================================================================

def _check_playfair_invariants_6x6play_to_trans(
    u_arr: np.ndarray,
    off: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized arbitrary-Playfair invariant filter for Order `6x6Play -> Trans`.

    u_arr: shape (M, 97) uint8 where u_arr[m, i] = CT_36[perm_m[i]].
    Returns boolean masks of shape (M,):
      - ok_no_double: no doubled digraph (U[i] != U[i+1] for all digraphs i = off, off+2, ...)
      - ok_no_fixed:  no fixed crib letter (U[pos] != P[pos] for all 24 cribs)
      - ok_all:       ok_no_double & ok_no_fixed & (bijection + reversal + no-swap on complete crib digraphs)
    """
    m_cnt = u_arr.shape[0]
    starts = np.arange(off, N - 1, 2)
    # 1. No doubled CT digraph in U
    ok_no_double = np.all(u_arr[:, starts] != u_arr[:, starts + 1], axis=1)

    # 2. No fixed letter at any of the 24 crib positions
    ok_no_fixed = np.all(u_arr[:, CRIB_POS_ARR] != CRIB_PT_36[None, :], axis=1)

    # 3. Bijection + reversal + no-swap on complete crib digraphs (checked on survivors of 1 & 2)
    crib_set = set(CRIB_POS)
    complete_pairs = [
        (i, i + 1, CHAR_TO_36[CRIB_CHARS[i]], CHAR_TO_36[CRIB_CHARS[i + 1]])
        for i in range(off, N - 1, 2)
        if i in crib_set and (i + 1) in crib_set
    ]
    ok_all = ok_no_double & ok_no_fixed
    surv_idx = np.flatnonzero(ok_all)
    for m in surv_idx:
        row = u_arr[m]
        fwd: dict[tuple[int, int], tuple[int, int]] = {}
        rev: dict[tuple[int, int], tuple[int, int]] = {}
        valid = True
        for i0, i1, p0, p1 in complete_pairs:
            c0, c1 = int(row[i0]), int(row[i1])
            # No swap in 6x6 Playfair: E(p0, p1) != (p1, p0)
            if c0 == p1 and c1 == p0:
                valid = False
                break
            # Check both (p0, p1) -> (c0, c1) and reversal (p1, p0) -> (c1, c0)
            for pp, cc in (((p0, p1), (c0, c1)), ((p1, p0), (c1, c0))):
                prev_c = fwd.get(pp)
                if prev_c is not None and prev_c != cc:
                    valid = False
                    break
                prev_p = rev.get(cc)
                if prev_p is not None and prev_p != pp:
                    valid = False
                    break
                fwd[pp] = cc
                rev[cc] = pp
            if not valid:
                break
        if not valid:
            ok_all[m] = False

    return ok_no_double, ok_no_fixed, ok_all


def _precompute_playfair_26_tables(
    sqs: list[str], sq_pos: list[dict[str, tuple[int, int]]]
) -> tuple[np.ndarray, np.ndarray]:
    """For each of the 27 6x6 squares, build (676,) uint8 tables dec1, dec2
    mapping (a*26 + b) -> (p1_36, p2_36) for A-Z ciphertext digraphs.
    """
    n_sq = len(sqs)
    dec1 = np.empty((n_sq, 676), dtype=np.uint8)
    dec2 = np.empty((n_sq, 676), dtype=np.uint8)
    for s in range(n_sq):
        sq = sqs[s]
        pos = sq_pos[s]
        for a in range(26):
            r1, c1 = pos[STD_ALPHABET[a]]
            for b in range(26):
                r2, c2 = pos[STD_ALPHABET[b]]
                if r1 == r2:
                    p1 = sq[r1 * 6 + (c1 - 1) % 6]
                    p2 = sq[r2 * 6 + (c2 - 1) % 6]
                elif c1 == c2:
                    p1 = sq[((r1 - 1) % 6) * 6 + c1]
                    p2 = sq[((r2 - 1) % 6) * 6 + c2]
                else:
                    p1 = sq[r1 * 6 + c2]
                    p2 = sq[r2 * 6 + c1]
                k = a * 26 + b
                dec1[s, k] = CHAR_TO_36[p1]
                dec2[s, k] = CHAR_TO_36[p2]
    return dec1, dec2


def run_part_b(
    sq_names: list[str],
    sqs: list[str],
    sq_pos: list[dict[str, tuple[int, int]]],
    perms: list[tuple[int, ...]],
    perm_labels: list[str],
    ct: str = K4_CIPHERTEXT,
) -> dict:
    t0 = time.perf_counter()
    ct_arr = np.array([CHAR_TO_36[c] for c in ct], dtype=np.uint8)
    perms_arr = np.array(perms, dtype=np.int32)  # (M, 97)
    m_cnt = len(perms)
    n_sq = len(sqs)

    # U_all[m, i] = ct[perms[m][i]] (shape (M, 97), values in 0..25)
    u_all = ct_arr[perms_arr]
    perms_crib = perms_arr[:, CRIB_POS_ARR]  # (M, 24)

    # =========================================================================
    # B1: 6x6Play -> Trans
    # =========================================================================
    t_b1 = time.perf_counter()
    inv_stats_b1: dict[int, dict[str, int]] = {}
    dec1_tbl, dec2_tbl = _precompute_playfair_26_tables(sqs, sq_pos)

    b1_best_crib = -1
    b1_best_ioc = 0.0
    b1_best_info: dict = {}
    b1_tested = 0

    for off in (0, 1):
        ok_nd, ok_nf, ok_all = _check_playfair_invariants_6x6play_to_trans(u_all, off)
        inv_stats_b1[off] = {
            "total_perms": m_cnt,
            "pass_no_double": int(ok_nd.sum()),
            "pass_no_fixed": int(ok_nf.sum()),
            "pass_all_invariants": int(ok_all.sum()),
        }

        # Exact vectorized evaluation of all 27 keyed 6x6 Playfair squares across ALL M perms
        # Map each crib position to its digraph (d_start, is_second)
        digraph_starts: list[int] = []
        d_map: dict[int, int] = {}
        crib_d_idx: list[int] = []
        crib_is_second: list[bool] = []
        for pos in CRIB_POS:
            d_start = pos if (pos % 2 == off) else (pos - 1)
            if d_start not in d_map:
                d_map[d_start] = len(digraph_starts)
                digraph_starts.append(d_start)
            crib_d_idx.append(d_map[d_start])
            crib_is_second.append(pos % 2 != off)

        d_starts_arr = np.array(digraph_starts, dtype=np.int32)
        u_pair = u_all[:, d_starts_arr].astype(np.int32) * 26 + u_all[:, d_starts_arr + 1].astype(np.int32)
        c_d_idx = np.array(crib_d_idx, dtype=np.int32)
        c_is_sec = np.array(crib_is_second, dtype=bool)
        first_mask = ~c_is_sec
        sec_mask = c_is_sec
        first_d = c_d_idx[first_mask]
        sec_d = c_d_idx[sec_mask]
        pt_first = CRIB_PT_36[first_mask][None, :]
        pt_sec = CRIB_PT_36[sec_mask][None, :]

        for s in range(n_sq):
            b1_tested += m_cnt
            p1_dec = dec1_tbl[s][u_pair[:, first_d]]
            p2_dec = dec2_tbl[s][u_pair[:, sec_d]]
            scores = (p1_dec == pt_first).sum(axis=1) + (p2_dec == pt_sec).sum(axis=1)
            mx = int(scores.max())
            if mx >= b1_best_crib:
                for m_i in np.flatnonzero(scores == mx)[:5]:
                    u_str = "".join(ct[idx] for idx in perms[int(m_i)])
                    pt = decrypt_playfair_6x6(u_str, sqs[s], sq_pos[s], off)
                    ioc = _ioc_alpha(pt)
                    if mx > b1_best_crib or (mx == b1_best_crib and ioc > b1_best_ioc):
                        b1_best_crib = mx
                        b1_best_ioc = ioc
                        b1_best_info = {
                            "order": "6x6Play->Trans",
                            "square": sq_names[s],
                            "off": off,
                            "trans": perm_labels[int(m_i)],
                            "crib": mx,
                            "ioc": ioc,
                            "passes_std_inv": bool(ok_all[int(m_i)]),
                            "pt": pt,
                        }
    t_b1 = time.perf_counter() - t_b1

    # =========================================================================
    # B2: Trans -> 6x6Play
    # =========================================================================
    t_b2 = time.perf_counter()
    # Arbitrary-Playfair no-fixed-letter filter (even ignoring K4 CT doubled digraphs)
    b2_no_fixed = int(np.all(u_all[:, CRIB_POS_ARR] != CRIB_PT_36[None, :], axis=1).sum())
    b2_best_crib = -1
    b2_best_ioc = 0.0
    b2_best_info: dict = {}
    b2_tested = 0

    for s in range(n_sq):
        for off in (0, 1):
            v_str = decrypt_playfair_6x6(ct, sqs[s], sq_pos[s], off)
            v_arr = np.array([CHAR_TO_36[c] for c in v_str], dtype=np.uint8)
            scores = (v_arr[perms_crib] == CRIB_PT_36[None, :]).sum(axis=1)
            b2_tested += m_cnt
            mx = int(scores.max())
            if mx >= b2_best_crib:
                for m_i in np.flatnonzero(scores == mx)[:5]:
                    pt = "".join(v_str[idx] for idx in perms[int(m_i)])
                    ioc = _ioc_alpha(pt)
                    if mx > b2_best_crib or (mx == b2_best_crib and ioc > b2_best_ioc):
                        b2_best_crib = mx
                        b2_best_ioc = ioc
                        b2_best_info = {
                            "order": "Trans->6x6Play",
                            "square": sq_names[s],
                            "off": off,
                            "trans": perm_labels[int(m_i)],
                            "crib": mx,
                            "ioc": ioc,
                            "pt": pt,
                        }
    t_b2 = time.perf_counter() - t_b2

    # =========================================================================
    # B3: Trans -> 6x6FourSquare (2 bases x 27 TR x 27 BL x 2 offsets x M perms)
    # =========================================================================
    t_b3 = time.perf_counter()
    b3_best_crib = -1
    b3_best_ioc = 0.0
    b3_best_info: dict = {}
    b3_tested = 0

    for bi in (0, 1):  # STD, KRYPTOS
        b_name = sq_names[bi]
        b_sq = sqs[bi]
        for ti in range(n_sq):
            tr_p = sq_pos[ti]
            for li in range(n_sq):
                bl_p = sq_pos[li]
                for off in (0, 1):
                    v_str = decrypt_four_square_6x6(ct, b_sq, tr_p, bl_p, off)
                    v_arr = np.array([CHAR_TO_36[c] for c in v_str], dtype=np.uint8)
                    scores = (v_arr[perms_crib] == CRIB_PT_36[None, :]).sum(axis=1)
                    b3_tested += m_cnt
                    mx = int(scores.max())
                    if mx >= b3_best_crib:
                        for m_i in np.flatnonzero(scores == mx)[:3]:
                            pt = "".join(v_str[idx] for idx in perms[int(m_i)])
                            ioc = _ioc_alpha(pt)
                            if mx > b3_best_crib or (mx == b3_best_crib and ioc > b3_best_ioc):
                                b3_best_crib = mx
                                b3_best_ioc = ioc
                                b3_best_info = {
                                    "order": "Trans->6x6FourSq",
                                    "base": b_name,
                                    "TR": sq_names[ti],
                                    "BL": sq_names[li],
                                    "off": off,
                                    "trans": perm_labels[int(m_i)],
                                    "crib": mx,
                                    "ioc": ioc,
                                    "pt": pt,
                                }
    t_b3 = time.perf_counter() - t_b3

    # =========================================================================
    # B4: 6x6FourSquare -> Trans (exact bitmask factorization of TR and BL!)
    # =========================================================================
    t_b4 = time.perf_counter()
    b4_best_crib = -1
    b4_best_ioc = 0.0
    b4_best_info: dict = {}
    b4_tested = 0

    # Precompute row and col lookup tables (27, 26) for A-Z in each 6x6 square
    sq_row26 = np.empty((n_sq, 26), dtype=np.uint8)
    sq_col26 = np.empty((n_sq, 26), dtype=np.uint8)
    for s in range(n_sq):
        pos = sq_pos[s]
        for a in range(26):
            r, c = pos[STD_ALPHABET[a]]
            sq_row26[s, a] = r
            sq_col26[s, a] = c

    bit_weights = (np.uint32(1) << np.arange(24, dtype=np.uint32))

    for bi in (0, 1):  # STD, KRYPTOS
        b_name = sq_names[bi]
        b_sq = sqs[bi]
        b_pos = sq_pos[bi]
        pt_row = np.array([b_pos[ch][0] for ch in CRIB_PT_CHARS], dtype=np.uint8)
        pt_col = np.array([b_pos[ch][1] for ch in CRIB_PT_CHARS], dtype=np.uint8)

        for off in (0, 1):
            # For each crib index k (at position pos = CRIB_POS[k]):
            #   If pos % 2 == off (first char of digraph):
            #     TR checks TR_row[U[pos]]   == pt_row[k]
            #     BL checks BL_col[U[pos+1]] == pt_col[k]
            #   Else (second char of digraph):
            #     TR checks TR_col[U[pos-1]] == pt_col[k]
            #     BL checks BL_row[U[pos]]   == pt_row[k]
            is_first = np.array([(pos % 2 == off) for pos in CRIB_POS], dtype=bool)
            tr_u_pos = np.array([pos if (pos % 2 == off) else (pos - 1) for pos in CRIB_POS], dtype=np.int32)
            bl_u_pos = np.array([(pos + 1) if (pos % 2 == off) else pos for pos in CRIB_POS], dtype=np.int32)

            u_tr = u_all[:, tr_u_pos]  # (M, 24)
            u_bl = u_all[:, bl_u_pos]  # (M, 24)

            tr_target = np.where(is_first, pt_row, pt_col)  # (24,)
            bl_target = np.where(is_first, pt_col, pt_row)  # (24,)

            tr_masks = np.zeros((n_sq, m_cnt), dtype=np.uint32)
            bl_masks = np.zeros((n_sq, m_cnt), dtype=np.uint32)

            first_idx = np.flatnonzero(is_first)
            sec_idx = np.flatnonzero(~is_first)

            for s in range(n_sq):
                # TR bits
                tr_ok = np.empty((m_cnt, 24), dtype=bool)
                tr_ok[:, first_idx] = sq_row26[s][u_tr[:, first_idx]] == tr_target[None, first_idx]
                tr_ok[:, sec_idx] = sq_col26[s][u_tr[:, sec_idx]] == tr_target[None, sec_idx]
                tr_masks[s] = (tr_ok * bit_weights[None, :]).sum(axis=1, dtype=np.uint32)

                # BL bits
                bl_ok = np.empty((m_cnt, 24), dtype=bool)
                bl_ok[:, first_idx] = sq_col26[s][u_bl[:, first_idx]] == bl_target[None, first_idx]
                bl_ok[:, sec_idx] = sq_row26[s][u_bl[:, sec_idx]] == bl_target[None, sec_idx]
                bl_masks[s] = (bl_ok * bit_weights[None, :]).sum(axis=1, dtype=np.uint32)

            # Combine all 27 TR x 27 BL x M perms exactly
            for ti in range(n_sq):
                comb = tr_masks[ti][None, :] & bl_masks  # (27, M) uint32
                scores = POP12[comb & np.uint32(0xFFF)] + POP12[comb >> np.uint32(12)]
                b4_tested += n_sq * m_cnt
                mx = int(scores.max())
                if mx >= b4_best_crib:
                    li_arr, m_arr = np.nonzero(scores == mx)
                    for li, m_i in zip(li_arr[:3], m_arr[:3]):
                        u_str = "".join(ct[idx] for idx in perms[int(m_i)])
                        pt = decrypt_four_square_6x6(u_str, b_sq, sq_pos[ti], sq_pos[int(li)], off)
                        ioc = _ioc_alpha(pt)
                        if mx > b4_best_crib or (mx == b4_best_crib and ioc > b4_best_ioc):
                            b4_best_crib = mx
                            b4_best_ioc = ioc
                            b4_best_info = {
                                "order": "6x6FourSq->Trans",
                                "base": b_name,
                                "TR": sq_names[ti],
                                "BL": sq_names[int(li)],
                                "off": off,
                                "trans": perm_labels[int(m_i)],
                                "crib": mx,
                                "ioc": ioc,
                                "pt": pt,
                            }
    t_b4 = time.perf_counter() - t_b4

    elapsed = time.perf_counter() - t0
    return {
        "inv_stats_b1": inv_stats_b1,
        "b2_no_fixed_survivors": b2_no_fixed,
        "b1": {"tested": b1_tested, "best_crib": b1_best_crib, "best_ioc": b1_best_ioc, "best": b1_best_info, "elapsed": t_b1},
        "b2": {"tested": b2_tested, "best_crib": b2_best_crib, "best_ioc": b2_best_ioc, "best": b2_best_info, "elapsed": t_b2},
        "b3": {"tested": b3_tested, "best_crib": b3_best_crib, "best_ioc": b3_best_ioc, "best": b3_best_info, "elapsed": t_b3},
        "b4": {"tested": b4_tested, "best_crib": b4_best_crib, "best_ioc": b4_best_ioc, "best": b4_best_info, "elapsed": t_b4},
        "total_tested": b1_tested + b2_tested + b3_tested + b4_tested,
        "elapsed": elapsed,
    }


# =============================================================================
# Synthetic Roundtrip Self-Tests
# =============================================================================

def run_self_tests(
    sq_names: list[str],
    sqs: list[str],
    sq_pos: list[dict[str, tuple[int, int]]],
) -> None:
    # Build a synthetic 97-char plaintext with exact K4 cribs and no adjacent repeats
    rng = np.random.default_rng(20260605)
    pt_chars = ["A"] * N
    for i in range(N):
        if i in CRIB_CHARS:
            pt_chars[i] = CRIB_CHARS[i]
        else:
            prev = pt_chars[i - 1] if i > 0 else ""
            nxt = CRIB_CHARS.get(i + 1, "")
            while True:
                ch = STD_ALPHABET[int(rng.integers(0, 26))]
                if ch != prev and ch != nxt:
                    pt_chars[i] = ch
                    break
    synth_pt = "".join(pt_chars)
    assert check_cribs(synth_pt)[0] == 24

    # 1. Playfair 6x6 roundtrip (off=0, 1)
    for off in (0, 1):
        c1 = encrypt_playfair_6x6(synth_pt, sqs[2], sq_pos[2], off)
        p1 = decrypt_playfair_6x6(c1, sqs[2], sq_pos[2], off)
        assert p1 == synth_pt, f"6x6 Playfair roundtrip failed for off={off}"

    # 2. Four-Square 6x6 roundtrip (off=0, 1, both bases)
    for bi in (0, 1):
        for off in (0, 1):
            c2 = encrypt_four_square_6x6(synth_pt, sq_pos[bi], sqs[3], sqs[9], off)
            p2 = decrypt_four_square_6x6(c2, sqs[bi], sq_pos[3], sq_pos[9], off)
            assert p2 == synth_pt, f"6x6 Four-Square roundtrip failed for bi={bi}, off={off}"

    # 3. Part A synthetic: Inner Periodic Vig (p=7, KRYPTOS) -> Outer 6x6 Playfair (PALIMPSEST, off=1)
    key_vig = "ABSCISS"
    m_vig = vigenere_encrypt(synth_pt, key_vig, alphabet=KRYPTOS_ALPHABET)
    ct_a1 = encrypt_playfair_6x6(m_vig, sqs[2], sq_pos[2], off=1)
    m_rec = decrypt_playfair_6x6(ct_a1, sqs[2], sq_pos[2], off=1)
    assert m_rec == m_vig
    kidx = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}
    pt_vals_k = [kidx[ch] for ch in CRIB_PT_CHARS]
    sc, bp, bm, bk = _best_periodic_score_for_intermediate(m_rec, KRYPTOS_ALPHABET, kidx, pt_vals_k)
    assert sc == 24 and bp == 7 and bm == "vigenere", f"Part A Vig self-test failed: {sc}, {bp}, {bm}"

    # 4. Part A synthetic: Inner Periodic Beaufort (p=11, STD) -> Outer 6x6 Four-Square (KRYPTOS, ABSCISSA, SANBORN, off=0)
    sidx = {c: i for i, c in enumerate(STD_ALPHABET)}
    key_beau = [sidx[c] for c in "BERLINCLOCK"]
    m_beau = "".join(STD_ALPHABET[(key_beau[i % 11] - sidx[ch]) % 26] for i, ch in enumerate(synth_pt))
    ct_a2 = encrypt_four_square_6x6(m_beau, sq_pos[1], sqs[3], sqs[9], off=0)
    m_rec2 = decrypt_four_square_6x6(ct_a2, sqs[1], sq_pos[3], sq_pos[9], off=0)
    assert m_rec2 == m_beau
    pt_vals_s = [sidx[ch] for ch in CRIB_PT_CHARS]
    sc2, bp2, bm2, bk2 = _best_periodic_score_for_intermediate(m_rec2, STD_ALPHABET, sidx, pt_vals_s)
    assert sc2 == 24 and bp2 == 11 and bm2 == "beaufort", f"Part A Beau self-test failed: {sc2}, {bp2}, {bm2}"

    # 5. Build a synthetic plaintext with non-cribs in A..R (rows 0..2 of STD)
    #    so 6x6 Playfair / Four-Square outputs stay purely A-Z (matching K4 CT).
    az_pool = STD_ALPHABET[:18]  # A..R
    p_az = ["A"] * N
    for i in range(N):
        if i in CRIB_CHARS:
            p_az[i] = CRIB_CHARS[i]
        else:
            prev = p_az[i - 1] if i > 0 else ""
            nxt = CRIB_CHARS.get(i + 1, "")
            while True:
                ch = az_pool[int(rng.integers(0, len(az_pool)))]
                if ch != prev and ch != nxt:
                    p_az[i] = ch
                    break
    synth_az = "".join(p_az)

    # 5a. Part B1 synthetic: 6x6Play -> Trans (STD, off=0)
    u_b1 = encrypt_playfair_6x6(synth_az, sqs[0], sq_pos[0], off=0)
    assert not any(ch.isdigit() for ch in u_b1), "B1 synthetic CT unexpectedly has digits"
    perm_b1 = _columnar_perm((2, 0, 4, 1, 3))
    inv_b1 = _invert_perm(perm_b1)
    ct_b1 = "".join(u_b1[idx] for idx in perm_b1)
    u_test_arr = np.array([[CHAR_TO_36[ct_b1[idx]] for idx in inv_b1]], dtype=np.uint8)
    ok_nd, ok_nf, ok_all = _check_playfair_invariants_6x6play_to_trans(u_test_arr, 0)
    assert bool(ok_nd[0]) and bool(ok_nf[0]) and bool(ok_all[0]), "B1 invariant self-test failed"
    res_b1 = run_part_b(sq_names, sqs, sq_pos, [perm_b1, inv_b1], ["fwd", "inv"], ct=ct_b1)
    assert res_b1["b1"]["best_crib"] == 24, f"B1 recovery self-test failed: {res_b1['b1']}"

    # 5b. Part B4 synthetic: 6x6FourSq -> Trans (base=STD, TR=BERLINCLOCK, BL=MERIDIAN, off=1)
    u_b4 = encrypt_four_square_6x6(synth_az, sq_pos[0], sqs[4], sqs[25], off=1)
    assert not any(ch.isdigit() for ch in u_b4), "B4 synthetic CT unexpectedly has digits"
    perm_b4 = _columnar_perm((5, 2, 0, 4, 1, 3))
    inv_b4 = _invert_perm(perm_b4)
    ct_b4 = "".join(u_b4[idx] for idx in perm_b4)
    res_b4 = run_part_b(sq_names, sqs, sq_pos, [perm_b4, inv_b4], ["fwd", "inv"], ct=ct_b4)
    assert res_b4["b4"]["best_crib"] == 24, f"B4 bitmask self-test failed: {res_b4['b4']}"

    # 5c. Part B2 synthetic: Trans -> 6x6Play (STD, off=1)
    perm_b2 = _columnar_perm((1, 3, 0, 2))
    inv_b2 = _invert_perm(perm_b2)
    v_b2 = "".join(synth_az[idx] for idx in perm_b2)
    ct_b2 = encrypt_playfair_6x6(v_b2, sqs[0], sq_pos[0], off=1)
    assert not any(ch.isdigit() for ch in ct_b2), "B2 synthetic CT unexpectedly has digits"
    res_b2 = run_part_b(sq_names, sqs, sq_pos, [perm_b2, inv_b2], ["fwd", "inv"], ct=ct_b2)
    assert res_b2["b2"]["best_crib"] == 24, f"B2 recovery self-test failed: {res_b2['b2']}"

    # 5d. Part B3 synthetic: Trans -> 6x6FourSq (base=STD, TR=LANGLEY, BL=SHADOW, off=0)
    ct_b3 = encrypt_four_square_6x6(v_b2, sq_pos[0], sqs[12], sqs[6], off=0)
    assert not any(ch.isdigit() for ch in ct_b3), "B3 synthetic CT unexpectedly has digits"
    res_b3 = run_part_b(sq_names, sqs, sq_pos, [perm_b2, inv_b2], ["fwd", "inv"], ct=ct_b3)
    assert res_b3["b3"]["best_crib"] == 24, f"B3 recovery self-test failed: {res_b3['b3']}"


def main() -> None:
    t_total = time.perf_counter()
    sq_names, sqs, sq_pos = build_squares()

    print("=== Experiment H65: Reverse-Order Poly->6x6Play/FourSq & Trans x 6x6Play/FourSq ===")
    t_st = time.perf_counter()
    run_self_tests(sq_names, sqs, sq_pos)
    print(f"[Self-tests] All synthetic roundtrip tests PASSED ({time.perf_counter() - t_st:.2f}s)")

    # Part A
    res_a = run_part_a(sq_names, sqs, sq_pos)
    print("\n--- Part A: Inner Periodic Vig/Beau/Var (p=1..15) -> Outer 6x6 Playfair / Four-Square ---")
    print(f"K4 CT doubled digraphs (unconditional standard-Playfair refutation):")
    print(f"  off=0: {len(res_a['doubled_ct_off0'])} -> {res_a['doubled_ct_off0']}")
    print(f"  off=1: {len(res_a['doubled_ct_off1'])} -> {res_a['doubled_ct_off1']}")
    print(f"Outer decryptions tested: {res_a['tested_outer']:,} (54 Playfair + 2,916 Four-Square)")
    print(f"Analytical periodic families tested: {res_a['tested_configs']:,} (2 alphas x 3 modes x 15 periods)")
    print(f"Best crib match: {res_a['best_crib']}/24 | IoC: {res_a['best_ioc']:.4f} | 24/24 hits: {len(res_a['hits_24'])}")
    print(f"Best config: {res_a['best_info']}")
    print(f"Part A elapsed: {res_a['elapsed']:.2f}s")

    # Part B
    perms, perm_labels, perm_counts = generate_all_transpositions()
    print("\n--- Part B: Transposition x 6x6 Playfair / 6x6 Four-Square ---")
    print(f"Unique 97-char transpositions (fwd & inv): {perm_counts}")
    res_b = run_part_b(sq_names, sqs, sq_pos, perms, perm_labels)
    print("Arbitrary 6x6 Playfair invariant filter (6x6Play -> Trans):")
    for off, st in res_b["inv_stats_b1"].items():
        pct = 100.0 * st["pass_all_invariants"] / st["total_perms"]
        print(
            f"  off={off}: no-doubled-CT={st['pass_no_double']}/{st['total_perms']}, "
            f"no-fixed-letter={st['pass_no_fixed']}/{st['total_perms']}, "
            f"all-3-invariants={st['pass_all_invariants']}/{st['total_perms']} ({pct:.2f}%)"
        )
    print(f"Trans -> 6x6Play: standard no-doubled-CT = 0/{perm_counts['total_unique']} (0.00%) at both off=0,1; "
          f"relaxed no-fixed-letter = {res_b['b2_no_fixed_survivors']}/{perm_counts['total_unique']}")

    for key, label in (
        ("b1", "B1 (6x6Play -> Trans)  "),
        ("b2", "B2 (Trans -> 6x6Play)  "),
        ("b3", "B3 (Trans -> 6x6FourSq)"),
        ("b4", "B4 (6x6FourSq -> Trans)"),
    ):
        d = res_b[key]
        print(
            f"{label}: tested={d['tested']:>10,} | crib_best={d['best_crib']:>2}/24 | "
            f"ioc={d['best_ioc']:.4f} | elapsed={d['elapsed']:.2f}s"
        )
        print(f"   best: {d['best']}")

    grand_tested = res_a["tested_configs"] + res_b["total_tested"]
    all_bests = [
        (res_a["best_crib"], res_a["best_ioc"], "Part A"),
        (res_b["b1"]["best_crib"], res_b["b1"]["best_ioc"], "B1"),
        (res_b["b2"]["best_crib"], res_b["b2"]["best_ioc"], "B2"),
        (res_b["b3"]["best_crib"], res_b["b3"]["best_ioc"], "B3"),
        (res_b["b4"]["best_crib"], res_b["b4"]["best_ioc"], "B4"),
    ]
    overall_crib, overall_ioc, overall_src = max(all_bests, key=lambda x: (x[0], x[1]))
    status = "promising" if overall_crib >= 20 else "ruled_out"

    print("\n=== H65 Summary ===")
    print(f"Total tested: {grand_tested:,}")
    print(f"Overall crib_best: {overall_crib}/24 (from {overall_src}) | IoC: {overall_ioc:.4f}")
    print(f"Recommended status: {status}")
    print(f"Total elapsed: {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()
