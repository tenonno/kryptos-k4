"""Experiment H28: Two-Stage Hybrid (Running Key x Columnar & K3-Matrix Transposition).

Closes the major blind spot from H14 (which only tested direct Running Key
without transposition) by combining the H14 pre-1990 historical/Kryptos corpus
(K0 Morse, K1-K3 PT & CT, Howard Carter's 1923 Tomb of Tut-Ankh-Amen breach
passage, JFK Berlin 1963, Reagan Wall 1987, Poe's Gold-Bug 1843, US Declaration
1776, US Constitution 1787, CIA John 8:32 — forward and reversed) with:

  Part A — Columnar Transposition:
    * Exhaustive w = 2..7 (all 5,912 permutations = 2!+3!+4!+5!+6!+7!, fwd & inv)
    * w = 8..14: Kryptos/historical keywords (STD & KRYPTOS col orders, fwd & inv)

  Part B — K3-Style Matrix Rotations:
    * Grids 98 (7x14, 14x7), 99 (9x11, 11x9), 100 (10x10)
    * All 16 standard matrix routes x pad-end/pad-start x fwd/inv
    * K3-style double 90-degree rotations x pad-end/pad-start x fwd/inv

Tested in BOTH composition orders:
  1. RK -> Trans  (Running Key substitution first, then Transposition)
  2. Trans -> RK  (Transposition first, then Running Key substitution)
across all 6 cipher modes: (STD, KRYPTOS) x (Vigenere, Beaufort, Variant Beaufort).

All vectorized solvers are verified with roundtrip assertions on synthetic
97-character plaintexts containing the K4 cribs before scanning K4.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.h14_running_key_quagmire4 import build_corpus, clean_alpha
from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    monogram_log_likelihood,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)

# ---------------------------------------------------------------------------
# Constants & Alphabet Lookup Tables
# ---------------------------------------------------------------------------

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
# Map index in target alphabet -> index in STD_ALPHABET (0..25)
ALPHA_TO_STD: dict[str, np.ndarray] = {
    name: np.array([ord(ch) - 65 for ch in alpha], dtype=np.uint8)
    for name, alpha in ALPHABETS.items()
}

CT_INT: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
PT_CRIB_INT: dict[str, np.ndarray] = {
    name: np.array(
        [ALPHA_IDX[name][CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16
    )
    for name in ALPHABETS
}

DECRYPT_FN = {
    "vig": vigenere_decrypt,
    "beau": beaufort_decrypt,
    "var": variant_beaufort_decrypt,
}

VARIANTS: list[tuple[str, str, str]] = [
    ("STD/vig", "STD", "vig"),
    ("STD/beau", "STD", "beau"),
    ("STD/var", "STD", "var"),
    ("KRYPTOS/vig", "KRYPTOS", "vig"),
    ("KRYPTOS/beau", "KRYPTOS", "beau"),
    ("KRYPTOS/var", "KRYPTOS", "var"),
]


# ---------------------------------------------------------------------------
# Permutation & Cipher Helpers
# ---------------------------------------------------------------------------

def invert_perm(perm: list[int]) -> list[int]:
    """Return inverse permutation inv such that inv[perm[j]] = j."""
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def apply_gather(text: str, pi: list[int]) -> str:
    """Apply gather permutation: Out[j] = In[pi[j]]."""
    return "".join(text[i] for i in pi)


def _enc_char(p_idx: int, k_idx: int, mode: str) -> int:
    if mode == "vig":
        return (p_idx + k_idx) % 26
    if mode == "beau":
        return (k_idx - p_idx) % 26
    if mode == "var":
        return (p_idx - k_idx) % 26
    raise ValueError(mode)


def rk_encrypt(plaintext: str, key: str, alphabet: str, mode: str) -> str:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return "".join(
        alphabet[_enc_char(idx[p], idx[k], mode)]
        for p, k in zip(plaintext, key)
    )


def decrypt_hybrid(
    ciphertext: str,
    key_window: str,
    sigma: list[int],
    alphabet: str,
    mode: str,
    order: str,
) -> str:
    """Decrypt a 97-char ciphertext under RK->Trans or Trans->RK.

    Here `sigma = pi^-1` where encryption transposition is `Out[j] = In[pi[j]]`.
    """
    dec = DECRYPT_FN[mode]
    if order == "RK->Trans":
        # Encryption: M = RK_enc(P, K); C[j] = M[pi[j]] => M[i] = C[sigma[i]]
        m = apply_gather(ciphertext, sigma)
        return dec(m, key_window, alphabet=alphabet)
    if order == "Trans->RK":
        # Encryption: M[j] = P[pi[j]]; C = RK_enc(M, K) => P[i] = M[sigma[i]]
        m = dec(ciphertext, key_window, alphabet=alphabet)
        return apply_gather(m, sigma)
    raise ValueError(order)


# ---------------------------------------------------------------------------
# Corpus Window & Bitmask Builder
# ---------------------------------------------------------------------------

@dataclass
class CorpusIndex:
    w_mask: np.ndarray            # shape (97, 26, M_windows), uint8
    windows_str: list[str]        # len M_windows, each 97-char string
    meta: list[tuple[str, str, int]]  # (source_name, direction, offset)
    corpus_stats: list[tuple[str, int, int]]  # (name, clean_len, n_windows_one_dir)

    @property
    def n_windows(self) -> int:
        return len(self.windows_str)


def build_corpus_index() -> CorpusIndex:
    """Build sliding 97-char windows (FWD & REV) and (97, 26, M) uint8 lookup mask."""
    corpus = build_corpus()
    windows_str: list[str] = []
    meta: list[tuple[str, str, int]] = []
    corpus_stats: list[tuple[str, int, int]] = []

    for name, raw_text in corpus:
        clean = clean_alpha(raw_text)
        if len(clean) < N:
            padded = (clean * ((N // len(clean)) + 2))[: len(clean) + N - 1]
            n_win = len(clean)
        else:
            padded = clean
            n_win = len(clean) - N + 1
        corpus_stats.append((name, len(clean), n_win))

        for direction, seq in (("FWD", padded), ("REV", padded[::-1])):
            for off in range(n_win):
                windows_str.append(seq[off : off + N])
                meta.append((name, direction, off))

    m_win = len(windows_str)
    # Convert all windows to (M, 97) uint8 in 0..25 (STD_ALPHABET)
    joined = "".join(windows_str).encode("ascii")
    w_arr = (np.frombuffer(joined, dtype=np.uint8) - 65).reshape(m_win, N)

    w_mask = np.zeros((N, 26, m_win), dtype=np.uint8)
    rows = np.arange(m_win, dtype=np.int32)
    for pos in range(N):
        w_mask[pos, w_arr[:, pos], rows] = 1

    return CorpusIndex(
        w_mask=w_mask,
        windows_str=windows_str,
        meta=meta,
        corpus_stats=corpus_stats,
    )


# ---------------------------------------------------------------------------
# Transposition Generators (Columnar + K3-Style Matrix Rotations)
# ---------------------------------------------------------------------------

KRYPTOS_KEYWORDS_8_14: list[str] = [
    # Length 8
    "ABSCISSA", "ILLUSION", "IQLUSION", "MAGNETIC", "VIRGINIA",
    "TREASURE", "POLYBIUS", "VIGENERE", "BEAUFORT", "QUESTION",
    "CHAMBERS", "LOCATION", "SHADOWED",
    # Length 9
    "NORTHEAST", "INVISIBLE", "ANTIPODES", "SCULPTURE", "COMPASSES",
    "LABYRINTH", "CLOCKWORK", "LODESTONE", "WORLDTIME",
    # Length 10
    "PALIMPSEST", "DESPARATLY", "PASSAGEWAY", "CIPHERTEXT",
    "ALEXANDRIA", "LONGITUDES", "BERLINWALL", "KRYPTOSKRY",
    # Length 11
    "BERLINCLOCK", "LUCIDMEMORY", "UNDERGROUND", "WELTZEITUHR",
    "TUTANKHAMEN", "TUTANKHAMUN", "COORDINATES", "INFORMATION",
    # Length 12
    "INTERPRETATU", "SHADOWFORCES", "HOWARDCARTER", "HIEROGLYPHIC",
    "SLOWLYDESPAR",
    # Length 13
    "EASTNORTHEAST", "VALLEYOFKINGS", "MAGNETICFIELD",
    # Length 14
    "ALEXANDERPLATZ", "KRYPTOSKRYPTOS", "BETWEENSHADOWS", "INVISIBLEFORCE",
]


def columnar_pi(width: int, col_order: tuple[int, ...], length: int = N) -> list[int]:
    """Standard incomplete columnar gather permutation: Out[j] = In[pi[j]]."""
    q, r = divmod(length, width)
    pi: list[int] = []
    for col in col_order:
        col_len = q + (1 if col < r else 0)
        for row in range(col_len):
            pi.append(row * width + col)
    return pi


def keyword_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> tuple[int, ...]:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return tuple(sorted(range(len(keyword)), key=lambda i: (idx[keyword[i]], i)))


def build_columnar_transpositions() -> tuple[list[str], list[list[int]], dict[str, int]]:
    """Build columnar sigmas:
      - ALL w=2..5 (152 perms, fwd/inv)
      - ALL w=6 (720 perms, fwd/inv)
      - ALL w=7 (5,040 perms, fwd/inv)
      - w=8..14: Kryptos/historical keywords (STD & KRYPTOS orders, fwd/inv)
    """
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    counts = {"w2_5": 0, "w6": 0, "w7": 0, "w8_14": 0}

    def add(bucket: str, desc: str, sigma: list[int]) -> None:
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            descs.append(desc)
            sigmas.append(sigma)
            counts[bucket] += 1

    # Exhaustive w = 2..5
    for w in range(2, 6):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm)
            add("w2_5", f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add("w2_5", f"col_w{w}_inv_{perm}", pi)

    # Exhaustive w = 6
    for perm in permutations(range(6)):
        pi = columnar_pi(6, perm)
        add("w6", f"col_w6_fwd_{perm}", invert_perm(pi))
        add("w6", f"col_w6_inv_{perm}", pi)

    # Exhaustive w = 7 (all 5,040 perms, fwd & inv)
    for perm in permutations(range(7)):
        pi = columnar_pi(7, perm)
        add("w7", f"col_w7_fwd_{perm}", invert_perm(pi))
        add("w7", f"col_w7_inv_{perm}", pi)

    # w = 8..14: Kryptos/historical keywords (STD & KRYPTOS orders)
    for kw in KRYPTOS_KEYWORDS_8_14:
        for aname, alpha in ALPHABETS.items():
            order = keyword_col_order(kw, alpha)
            pi = columnar_pi(len(kw), order)
            add("w8_14", f"col_kw_{kw}_{aname}_fwd", invert_perm(pi))
            add("w8_14", f"col_kw_{kw}_{aname}_inv", pi)

    return descs, sigmas, counts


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
    """Generate the 16 standard matrix routes/rotations for an h x w grid."""
    routes: dict[str, list[tuple[int, int]]] = {}
    routes["rot90_cw"] = [(r, c) for c in range(w) for r in range(h - 1, -1, -1)]
    routes["rot90_ccw"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h)]
    routes["rot180"] = [(r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1)]
    routes["col_tb_lr"] = [(r, c) for c in range(w) for r in range(h)]
    routes["col_bt_rl"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1)]
    routes["snake_row_lr"] = [
        (r, c) for r in range(h) for c in (range(w) if r % 2 == 0 else range(w - 1, -1, -1))
    ]
    routes["snake_row_rl"] = [
        (r, c) for r in range(h) for c in (range(w - 1, -1, -1) if r % 2 == 0 else range(w))
    ]
    routes["snake_col_tb"] = [
        (r, c) for c in range(w) for r in (range(h) if c % 2 == 0 else range(h - 1, -1, -1))
    ]
    routes["snake_col_bt"] = [
        (r, c) for c in range(w) for r in (range(h - 1, -1, -1) if c % 2 == 0 else range(h))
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
    assert len(routes) == 16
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
    return [cells[r * w + c] for r, c in coords if cells[r * w + c] != -1]


def build_matrix_transpositions() -> tuple[list[str], list[list[int]]]:
    """Build all 16 routes for 98 (7x14, 14x7), 99 (9x11, 11x9), 100 (10x10)
    with pad-end/pad-start, fwd/inv, plus K3-style double 90-degree rotations."""
    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, pi: list[int]) -> None:
        inv = invert_perm(pi)
        for suffix, s in (("fwd", inv), ("inv", pi)):
            t = tuple(s)
            if t not in seen:
                seen.add(t)
                descs.append(f"{desc}_{suffix}")
                sigmas.append(s)

    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add(f"grid_{h}x{w}_{pad_pos}_{rname}", pi)

    # K3-style double 90-degree rotations
    paired = [
        ((7, 14), (14, 7)),
        ((9, 11), (11, 9)),
        ((10, 10), (10, 10)),
    ]
    for (h1, w1), (h2, w2) in paired:
        r1 = grid_routes(h1, w1)
        r2 = grid_routes(h2, w2)
        for pad_pos in ("end", "start"):
            for d1 in ("rot90_cw", "rot90_ccw"):
                pi1 = route_pi(h1, w1, r1[d1], pad_pos=pad_pos)
                for d2 in ("rot90_cw", "rot90_ccw"):
                    pi2 = route_pi(h2, w2, r2[d2], pad_pos=pad_pos)
                    pi_comp = [pi1[j] for j in pi2]
                    add(f"dbl_{h1}x{w1}_{d1}_{h2}x{w2}_{d2}_{pad_pos}", pi_comp)

    return descs, sigmas


# ---------------------------------------------------------------------------
# Vectorized Hybrid Scanner
# ---------------------------------------------------------------------------

@dataclass
class Hit:
    part: str
    matches: int
    ioc: float
    mono_ll: float
    order: str
    variant: str
    trans_desc: str
    source: str
    direction: str
    offset: int
    pt_snip: str


def scan_transposition_family(
    part_name: str,
    descs: list[str],
    sigmas: list[list[int]],
    corpus_idx: CorpusIndex,
    ct_text: str = K4_CIPHERTEXT,
    top_k: int = 12,
    record_threshold: int = 7,
) -> dict:
    """Scan all sigmas x 6 variants x 2 orders against all corpus windows."""
    t0 = time.perf_counter()
    w_mask = corpus_idx.w_mask
    n_win = corpus_idx.n_windows
    n_sig = len(sigmas)

    # Build ciphertext integer arrays for ct_text (allows roundtrip testing on synthetic CT)
    ct_int = {
        aname: np.array([ALPHA_IDX[aname][ch] for ch in ct_text], dtype=np.int16)
        for aname in ALPHABETS
    }

    sig_arr = np.array(sigmas, dtype=np.int32)         # (S, 97)
    sig_crib = sig_arr[:, CRIB_POS]                    # (S, 24)

    # Precompute required keystream values (in STD 0..25) for each variant across all S sigmas
    # Shape per variant: (S, 24) uint8
    req_by_variant: list[tuple[str, str, str, np.ndarray]] = []
    for v_name, aname, mode in VARIANTS:
        c_at_crib = ct_int[aname][sig_crib]            # (S, 24) int16
        p_crib = PT_CRIB_INT[aname]                    # (24,) int16
        if mode == "vig":
            k_val = (c_at_crib - p_crib) % 26
        elif mode == "beau":
            k_val = (c_at_crib + p_crib) % 26
        else:
            k_val = (p_crib - c_at_crib) % 26
        k_std = ALPHA_TO_STD[aname][k_val]             # (S, 24) uint8
        req_by_variant.append((v_name, aname, mode, k_std))

    best_crib = 0
    best_by_order = {"RK->Trans": 0, "Trans->RK": 0}
    top_hits: list[Hit] = []
    min_top = record_threshold

    def maybe_record(
        m_val: int,
        win_idx: int,
        s_idx: int,
        order: str,
        v_name: str,
        aname: str,
        mode: str,
    ) -> None:
        nonlocal min_top
        src, direction, offset = corpus_idx.meta[win_idx]
        key_win = corpus_idx.windows_str[win_idx]
        pt = decrypt_hybrid(
            ct_text, key_win, sigmas[s_idx], ALPHABETS[aname], mode, order
        )
        m_chk, _ = check_cribs(pt)
        assert m_chk == m_val, f"Crib mismatch: fast={m_val} vs exact={m_chk}"
        ioc = index_of_coincidence(pt)
        m_ll = monogram_log_likelihood(pt)
        hit = Hit(
            part=part_name,
            matches=m_val,
            ioc=ioc,
            mono_ll=m_ll,
            order=order,
            variant=v_name,
            trans_desc=descs[s_idx],
            source=src,
            direction=direction,
            offset=offset,
            pt_snip=pt[:42],
        )
        top_hits.append(hit)
        top_hits.sort(key=lambda h: (h.matches, h.ioc, h.mono_ll), reverse=True)
        if len(top_hits) > top_k:
            top_hits.pop()
        if len(top_hits) == top_k:
            min_top = max(record_threshold, top_hits[-1].matches)

    for v_name, aname, mode, k_std_all in req_by_variant:
        for s_idx in range(n_sig):
            k_req = k_std_all[s_idx]

            # Order 1: RK -> Trans (crib positions fixed at CRIB_POS)
            scores1 = w_mask[CRIB_POS, k_req].sum(axis=0, dtype=np.uint8)
            m1 = int(scores1.max())
            if m1 > best_by_order["RK->Trans"]:
                best_by_order["RK->Trans"] = m1
            if m1 > best_crib:
                best_crib = m1
            if m1 >= min_top:
                w_idx = int(np.argmax(scores1))
                maybe_record(m1, w_idx, s_idx, "RK->Trans", v_name, aname, mode)

            # Order 2: Trans -> RK (crib positions mapped to sig_crib[s_idx])
            pos2 = sig_crib[s_idx]
            scores2 = w_mask[pos2, k_req].sum(axis=0, dtype=np.uint8)
            m2 = int(scores2.max())
            if m2 > best_by_order["Trans->RK"]:
                best_by_order["Trans->RK"] = m2
            if m2 > best_crib:
                best_crib = m2
            if m2 >= min_top:
                w_idx = int(np.argmax(scores2))
                maybe_record(m2, w_idx, s_idx, "Trans->RK", v_name, aname, mode)

    tested = n_sig * len(VARIANTS) * 2 * n_win
    elapsed = time.perf_counter() - t0
    return {
        "part": part_name,
        "n_sigmas": n_sig,
        "n_windows": n_win,
        "tested": tested,
        "best_crib": best_crib,
        "best_by_order": best_by_order,
        "top_hits": top_hits,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Roundtrip Verification
# ---------------------------------------------------------------------------

def run_roundtrip_self_test(corpus_idx: CorpusIndex) -> None:
    """Verify exact 24/24 recovery on synthetic ciphertexts for both orders,
    both alphabets, all 3 modes, and both columnar & matrix transpositions."""
    rng = random.Random(2026)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    assert check_cribs(synth_pt)[0] == NUM_CRIBS

    # Pick a real window from CARTER_TUT_1923 (FWD)
    target_w = next(
        i for i, (src, d, off) in enumerate(corpus_idx.meta)
        if src == "CARTER_TUT_1923" and d == "FWD" and off == 100
    )
    key_win = corpus_idx.windows_str[target_w]

    test_trans = [
        ("col_w7_KRYPTOS", columnar_pi(7, keyword_col_order("KRYPTOS"))),
        ("grid_7x14_rot90_cw", route_pi(7, 14, grid_routes(7, 14)["rot90_cw"], "end")),
    ]

    for t_name, pi in test_trans:
        sigma = invert_perm(pi)
        for v_name, aname, mode in VARIANTS:
            alpha = ALPHABETS[aname]
            for order in ("RK->Trans", "Trans->RK"):
                if order == "RK->Trans":
                    m = rk_encrypt(synth_pt, key_win, alpha, mode)
                    ct = apply_gather(m, pi)
                else:
                    m = apply_gather(synth_pt, pi)
                    ct = rk_encrypt(m, key_win, alpha, mode)

                # Verify decrypt_hybrid recovers exact plaintext
                rec_pt = decrypt_hybrid(ct, key_win, sigma, alpha, mode, order)
                assert rec_pt == synth_pt, f"Decrypt failed: {t_name} {v_name} {order}"

                # Verify vectorized scanner recovers 24/24 at exact window
                res = scan_transposition_family(
                    part_name="TEST",
                    descs=[t_name],
                    sigmas=[sigma],
                    corpus_idx=corpus_idx,
                    ct_text=ct,
                    top_k=3,
                    record_threshold=20,
                )
                assert res["best_crib"] == NUM_CRIBS, (
                    f"Scanner failed: {t_name} {v_name} {order} -> {res['best_crib']}"
                )
                top = res["top_hits"][0]
                assert top.order == order and top.variant == v_name
                assert top.source == "CARTER_TUT_1923" and top.direction == "FWD" and top.offset == 100


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    t_total = time.perf_counter()
    print("=" * 80)
    print("Experiment H28: Two-Stage Hybrid (Running Key x Columnar & K3-Matrix Transposition)")
    print("=" * 80)

    t_c = time.perf_counter()
    corpus_idx = build_corpus_index()
    print(f"[Setup] Built corpus index: {corpus_idx.n_windows:,} windows (FWD+REV across "
          f"{len(corpus_idx.corpus_stats)} pre-1990 texts) in {time.perf_counter() - t_c:.2f}s")
    print("  Corpus (A-Z len):", ", ".join(f"{n}({l})" for n, l, _ in corpus_idx.corpus_stats))

    t_rt = time.perf_counter()
    run_roundtrip_self_test(corpus_idx)
    print(f"[Verify] Roundtrip self-test PASSED (24/24 exact recovery across 2 trans x "
          f"6 modes x 2 orders = 24 cases) in {time.perf_counter() - t_rt:.2f}s")

    # Part A: Columnar Transposition
    col_descs, col_sigmas, col_counts = build_columnar_transpositions()
    print(f"\n[Part A] Columnar Transposition x Running Key")
    print(f"  Unique sigmas: {len(col_sigmas):,} "
          f"(w=2..5 exhaustive: {col_counts['w2_5']:,}, "
          f"w=6 exhaustive: {col_counts['w6']:,}, "
          f"w=7 exhaustive: {col_counts['w7']:,}, "
          f"w=8..14 kw: {col_counts['w8_14']:,})")
    res_a = scan_transposition_family(
        "PartA_Columnar", col_descs, col_sigmas, corpus_idx, top_k=10, record_threshold=7
    )
    print(f"  Alignments tested : {res_a['tested']:,}")
    print(f"  Best crib match   : {res_a['best_crib']}/24 "
          f"(RK->Trans: {res_a['best_by_order']['RK->Trans']}/24, "
          f"Trans->RK: {res_a['best_by_order']['Trans->RK']}/24)")
    print(f"  Elapsed           : {res_a['elapsed']:.2f}s")

    # Part B: K3-Style Matrix Rotations
    mat_descs, mat_sigmas = build_matrix_transpositions()
    print(f"\n[Part B] K3-Style Matrix Rotations (98/99/100 x 16 routes + double rot90) x Running Key")
    print(f"  Unique sigmas: {len(mat_sigmas):,}")
    res_b = scan_transposition_family(
        "PartB_Matrix", mat_descs, mat_sigmas, corpus_idx, top_k=10, record_threshold=7
    )
    print(f"  Alignments tested : {res_b['tested']:,}")
    print(f"  Best crib match   : {res_b['best_crib']}/24 "
          f"(RK->Trans: {res_b['best_by_order']['RK->Trans']}/24, "
          f"Trans->RK: {res_b['best_by_order']['Trans->RK']}/24)")
    print(f"  Elapsed           : {res_b['elapsed']:.2f}s")

    # Merge & print top overall hits
    all_hits = sorted(
        res_a["top_hits"] + res_b["top_hits"],
        key=lambda h: (h.matches, h.ioc, h.mono_ll),
        reverse=True,
    )[:12]

    print("\n" + "=" * 80)
    print("Top 12 Overall Hits:")
    print(f"  {'#':>2} {'Crib':>5} {'IoC':>7} {'MonoLL':>7}  {'Order':<9} {'Variant':<12} "
          f"{'Source(Dir@Off)':<28} {'Transposition'}")
    print("  " + "-" * 112)
    for rank, h in enumerate(all_hits, 1):
        src_tag = f"{h.source}({h.direction}@{h.offset})"
        print(
            f"  {rank:>2} {h.matches:>2}/24 {h.ioc:>7.4f} {h.mono_ll:>7.3f}  "
            f"{h.order:<9} {h.variant:<12} {src_tag:<28} {h.trans_desc}"
        )
    if all_hits:
        print(f"\n  Best hit PT[0..41]: {all_hits[0].pt_snip}")

    total_tested = res_a["tested"] + res_b["tested"]
    best_crib = max(res_a["best_crib"], res_b["best_crib"])
    best_ioc = all_hits[0].ioc if all_hits else 0.0
    total_elapsed = time.perf_counter() - t_total

    # Binomial expectation note: for M total trials of Bin(24, 1/26),
    # P(X >= 9) = 4.6e-9, P(X >= 10) = 2.6e-10, P(X >= 11) = 1.3e-11
    print("\n" + "=" * 80)
    print(
        f"SUMMARY: total_tested={total_tested:,} | total_sigmas={len(col_sigmas) + len(mat_sigmas):,} "
        f"| crib_best={best_crib}/24 | top_hit_ioc={best_ioc:.4f} | total_time={total_elapsed:.2f}s"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
