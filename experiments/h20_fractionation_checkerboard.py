"""Experiment H20: Extended Bifid, Fractionated Morse, Nihilist, and Straddling Checkerboard.

Tests four classic manual fractionation / coordinate cipher families that remained
untested after H08 (Trifid):

  A1. 2x13 & 13x2 Rectangular Bifid (26-letter exact grids, shifted/reversed tracks):
      - Fixed-grid sweep across p = 2..97 for STD, KRYPTOS, and 20 Kryptos keywords.
      - Exact Union-Find coordinate-constraint check over ALL 26! grids for p = 2..97,
        all cyclic shifts s = 1..p-1, and reversed-track variants.
  A2. 6x6 Extended Delastelle Bifid (26 letters + 10 digits/nulls):
      - Fixed-grid sweep across p = 2..97 for STD, KRYPTOS, and 20 Kryptos keywords.
      - Exact Union-Find coordinate-constraint check over ALL 6x6 placements of A-Z.
  B.  Fractionated Morse (26 trigrams of {., -, x} excluding xxx -> A-Z):
      - Exact bijection & Morse-syntax constraint check across ALL 26! keys and ALL
        valid start offsets (o1, o2) in the 291-trit stream for EASTNORTHEAST and
        BERLINCLOCK (both unspaced and word-spaced variants).
      - Fixed-key decryption sweep for STD, KRYPTOS, and 20 Kryptos keywords.
  C1. Dual-Period 2D Nihilist (2x13 / 13x2 Mod-2 & Mod-13 coordinate addition):
      - Independent row period p_r and column period p_c (can yield aperiodic
        lcm(p_r, p_c) > 97!).
  C2. Straddling Checkerboard + Mod-10 Repeating Key / VIC Chain-Addition:
      - Re-encoded letter-output checkerboard test across classic top-8 layouts and
        escape pairs for periodic mod-10 keys (p = 1..12) and VIC lag recurrences.
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

N_LEN = len(K4_CIPHERTEXT)
CHAR_TO_ID = {ch: i for i, ch in enumerate(STD_ALPHABET)}
CT_IDS = [CHAR_TO_ID[ch] for ch in K4_CIPHERTEXT]
CRIB_ITEMS = sorted((pos, CHAR_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
TOTAL_CRIBS = len(CRIB_ITEMS)

KEYWORDS = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "SHADOW",
    "LIGHT",
    "MENGENLEHREUHR",
    "CLOCK",
    "BERLIN",
    "NORTHEAST",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "EGYPT",
    "CARTER",
    "WEBSTER",
]

MORSE_ENCODE: dict[str, str] = {
    "A": ".-",
    "B": "-...",
    "C": "-.-.",
    "D": "-..",
    "E": ".",
    "F": "..-.",
    "G": "--.",
    "H": "....",
    "I": "..",
    "J": ".---",
    "K": "-.-",
    "L": ".-..",
    "M": "--",
    "N": "-.",
    "O": "---",
    "P": ".--.",
    "Q": "--.-",
    "R": ".-.",
    "S": "...",
    "T": "-",
    "U": "..-",
    "V": "...-",
    "W": ".--",
    "X": "-..-",
    "Y": "-.--",
    "Z": "--..",
}
MORSE_DECODE: dict[str, str] = {v: k for k, v in MORSE_ENCODE.items()}


def build_keyword_grids() -> list[tuple[str, str]]:
    """Build STD, KRYPTOS, and 20 Kryptos keyword 26-char alphabets (deduplicated)."""
    grids: list[tuple[str, str]] = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
    ]
    seen = {STD_ALPHABET, KRYPTOS_ALPHABET}
    for kw in KEYWORDS:
        g_std = make_keyed_alphabet(kw, STD_ALPHABET)
        if g_std not in seen:
            grids.append((f"{kw}(STD)", g_std))
            seen.add(g_std)
        g_kry = make_keyed_alphabet(kw, KRYPTOS_ALPHABET)
        if g_kry not in seen:
            grids.append((f"{kw}(KRY)", g_kry))
            seen.add(g_kry)
    return grids


# =============================================================================
# Union-Find helper
# =============================================================================
class UnionFind:
    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


# =============================================================================
# PART A1: 2x13 & 13x2 Rectangular Bifid (Shifted-Coordinate / Reversed-Track)
# =============================================================================
def rect_bifid_maps(n: int, period: int, mode: str, shift: int = 1) -> tuple[list[int], list[int]]:
    """Return (row_src, col_src) maps for decryption of a 2x13 grid.

    For each plaintext position i:
      row(PT[i]) = row(CT[row_src[i]])
      col(PT[i]) = col(CT[col_src[i]])

    Modes:
      - 'shift_col': c_row[k] = p_row[k], c_col[k] = p_col[(k + shift) % m]
        => p_row[i] = c_row[i], p_col[i] = c_col[(i - shift) % m]
      - 'shift_row': c_row[k] = p_row[(k + shift) % m], c_col[k] = p_col[k]
        => p_row[i] = c_row[(i - shift) % m], p_col[i] = c_col[i]
      - 'rev_col':   c_row[k] = p_row[k], c_col[k] = p_col[m - 1 - k]
      - 'rev_row':   c_row[k] = p_row[m - 1 - k], c_col[k] = p_col[k]
    """
    row_src = [0] * n
    col_src = [0] * n
    for start in range(0, n, period):
        m = min(period, n - start)
        if mode == "shift_col":
            s = shift % m
            for i in range(m):
                row_src[start + i] = start + i
                col_src[start + i] = start + ((i - s) % m)
        elif mode == "shift_row":
            s = shift % m
            for i in range(m):
                row_src[start + i] = start + ((i - s) % m)
                col_src[start + i] = start + i
        elif mode == "rev_col":
            for i in range(m):
                row_src[start + i] = start + i
                col_src[start + i] = start + (m - 1 - i)
        elif mode == "rev_row":
            for i in range(m):
                row_src[start + i] = start + (m - 1 - i)
                col_src[start + i] = start + i
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return row_src, col_src


def rect_bifid_encrypt(pt: str, grid: str, period: int, mode: str, shift: int = 1) -> str:
    inv = {ch: idx for idx, ch in enumerate(grid)}
    out: list[str] = []
    n = len(pt)
    for start in range(0, n, period):
        block = pt[start : start + period]
        m = len(block)
        rows = [inv[ch] // 13 for ch in block]
        cols = [inv[ch] % 13 for ch in block]
        if mode == "shift_col":
            s = shift % m
            for k in range(m):
                out.append(grid[rows[k] * 13 + cols[(k + s) % m]])
        elif mode == "shift_row":
            s = shift % m
            for k in range(m):
                out.append(grid[rows[(k + s) % m] * 13 + cols[k]])
        elif mode == "rev_col":
            for k in range(m):
                out.append(grid[rows[k] * 13 + cols[m - 1 - k]])
        elif mode == "rev_row":
            for k in range(m):
                out.append(grid[rows[m - 1 - k] * 13 + cols[k]])
    return "".join(out)


def rect_bifid_decrypt_fast(
    ct_ids: list[int],
    grid_ids: list[int],
    row_of: list[int],
    col_of: list[int],
    row_src: list[int],
    col_src: list[int],
) -> list[int]:
    return [
        grid_ids[row_of[ct_ids[row_src[i]]] * 13 + col_of[ct_ids[col_src[i]]]]
        for i in range(len(ct_ids))
    ]


def check_rect_bifid_exact_2x13(
    ct_ids: list[int],
    crib_items: list[tuple[int, int]],
    row_src: list[int],
    col_src: list[int],
) -> tuple[bool, str]:
    """Exact constraint check for ANY 26! 2x13 grid.

    Returns (feasible, reason). If feasible is False, it is mathematically
    impossible for ANY 26! 2x13 grid to satisfy all 24 cribs.
    """
    uf_r = UnionFind(26)
    uf_c = UnionFind(26)
    for pos, p_id in crib_items:
        uf_r.union(p_id, ct_ids[row_src[pos]])
        uf_c.union(p_id, ct_ids[col_src[pos]])

    # 1. Column capacity: every column in 2x13 has size at most 2
    col_sizes: dict[int, int] = {}
    for ch in range(26):
        rc = uf_c.find(ch)
        col_sizes[rc] = col_sizes.get(rc, 0) + 1
        if col_sizes[rc] > 2:
            return False, "col_size>2"

    # 2. Row capacity & exact 13+13 partitionability
    row_sizes: dict[int, int] = {}
    for ch in range(26):
        rr = uf_r.find(ch)
        row_sizes[rr] = row_sizes.get(rr, 0) + 1
        if row_sizes[rr] > 13:
            return False, "row_size>13"

    # Subset sum: can row_sizes partition into 13 + 13?
    mask = 1
    for sz in row_sizes.values():
        mask |= mask << sz
    if not (mask & (1 << 13)):
        return False, "row_no_13_partition"

    # 3. Bijection: no two distinct letters can share both row class and col class
    seen_pairs: set[tuple[int, int]] = set()
    for ch in range(26):
        pair = (uf_r.find(ch), uf_c.find(ch))
        if pair in seen_pairs:
            return False, "bijection_collision"
        seen_pairs.add(pair)

    return True, "ok"


def run_part_a1_rect_bifid(grids: list[tuple[str, str]]) -> dict:
    """Run fixed-grid sweep and exact 26! Union-Find check for 2x13 & 13x2 Bifid."""
    # Fixed-grid sweep
    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None
    total_fixed = 0

    # Precompute schedules for standard modes
    fixed_modes = [("shift_col", 1), ("shift_row", 1), ("rev_col", 0), ("rev_row", 0)]
    schedules = {
        (p, mode, s): rect_bifid_maps(N_LEN, p, mode, s)
        for p in range(2, N_LEN + 1)
        for mode, s in fixed_modes
    }

    for gname, gstr in grids:
        grid_ids = [CHAR_TO_ID[c] for c in gstr]
        row_of = [0] * 26
        col_of = [0] * 26
        for idx, cid in enumerate(grid_ids):
            row_of[cid] = idx // 13
            col_of[cid] = idx % 13

        for p in range(2, N_LEN + 1):
            for mode, s in fixed_modes:
                row_src, col_src = schedules[(p, mode, s)]
                pt_ids = rect_bifid_decrypt_fast(CT_IDS, grid_ids, row_of, col_of, row_src, col_src)
                cribs = sum(1 for pos, tid in CRIB_ITEMS if pt_ids[pos] == tid)
                total_fixed += 1
                if cribs >= best_crib:
                    pt_str = "".join(STD_ALPHABET[c] for c in pt_ids)
                    ioc = index_of_coincidence(pt_str)
                    if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                        best_crib = cribs
                        best_ioc = ioc
                        best_rec = {
                            "grid": gname,
                            "period": p,
                            "mode": mode,
                            "shift": s,
                            "cribs": cribs,
                            "ioc": ioc,
                            "mll": monogram_log_likelihood(pt_str),
                            "pt": pt_str,
                        }

    # Exact 26! Union-Find sweep across ALL p = 2..97, ALL shifts s = 1..p-1 (both 2x13 & 13x2), plus rev_col/rev_row
    exact_total = 0
    exact_feasible: list[tuple[int, str, int]] = []
    reasons: dict[str, int] = {}

    for p in range(2, N_LEN + 1):
        # shift_col and shift_row for all s = 1..p-1
        for s in range(1, p):
            for mode in ("shift_col", "shift_row"):
                row_src, col_src = rect_bifid_maps(N_LEN, p, mode, s)
                ok, reason = check_rect_bifid_exact_2x13(CT_IDS, CRIB_ITEMS, row_src, col_src)
                exact_total += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                if ok:
                    exact_feasible.append((p, mode, s))
        # rev_col and rev_row
        for mode in ("rev_col", "rev_row"):
            row_src, col_src = rect_bifid_maps(N_LEN, p, mode, 0)
            ok, reason = check_rect_bifid_exact_2x13(CT_IDS, CRIB_ITEMS, row_src, col_src)
            exact_total += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            if ok:
                exact_feasible.append((p, mode, 0))

    return {
        "fixed_tested": total_fixed,
        "fixed_crib_best": best_crib,
        "fixed_ioc_best": best_ioc,
        "fixed_best_rec": best_rec,
        "exact_tested": exact_total,
        "exact_feasible_count": len(exact_feasible),
        "exact_feasible_samples": exact_feasible[:10],
        "exact_reasons": reasons,
    }


# =============================================================================
# PART A2: 6x6 Extended Delastelle Bifid (26 letters + 10 digits)
# =============================================================================
ALPHA36 = STD_ALPHABET + "0123456789"
CHAR36_TO_ID = {ch: i for i, ch in enumerate(ALPHA36)}


def bifid6_encrypt(pt: str, grid36: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(grid36)}
    out: list[str] = []
    n = len(pt)
    for start in range(0, n, period):
        block = pt[start : start + period]
        m = len(block)
        rows = [inv[ch] // 6 for ch in block]
        cols = [inv[ch] % 6 for ch in block]
        seq = rows + cols
        for k in range(m):
            out.append(grid36[seq[2 * k] * 6 + seq[2 * k + 1]])
    return "".join(out)


def bifid6_schedule(ct_ids: list[int], period: int) -> tuple[list[int], list[int]]:
    """Precompute u0, u1 for 6x6 Delastelle Bifid decryption.

    coord[ch * 2 + 0] = row(ch), coord[ch * 2 + 1] = col(ch).
    """
    n = len(ct_ids)
    u0: list[int] = []
    u1: list[int] = []
    for start in range(0, n, period):
        m = min(period, n - start)
        for i in range(m):
            t0 = i
            t1 = m + i
            u0.append(ct_ids[start + (t0 // 2)] * 2 + (t0 % 2))
            u1.append(ct_ids[start + (t1 // 2)] * 2 + (t1 % 2))
    return u0, u1


def check_bifid6_exact(
    ct_ids: list[int],
    crib_items: list[tuple[int, int]],
    period: int,
) -> tuple[bool, str]:
    """Exact Union-Find constraint check for ANY 6x6 placement of A-Z."""
    u0, u1 = bifid6_schedule(ct_ids, period)
    # 52 coordinate variables: ch*2 + 0 = row(ch), ch*2 + 1 = col(ch) for ch in 0..25
    uf = UnionFind(52)
    for pos, p_id in crib_items:
        uf.union(p_id * 2, u0[pos])
        uf.union(p_id * 2 + 1, u1[pos])

    # 1. Bijection: no two distinct letters share both row class and col class
    seen: set[tuple[int, int]] = set()
    for ch in range(26):
        pair = (uf.find(ch * 2), uf.find(ch * 2 + 1))
        if pair in seen:
            return False, "bijection_collision"
        seen.add(pair)

    # 2. Capacity: at most 6 letters can share the same row, and at most 6 the same col
    row_cnt: dict[int, int] = {}
    col_cnt: dict[int, int] = {}
    for ch in range(26):
        rr = uf.find(ch * 2)
        rc = uf.find(ch * 2 + 1)
        row_cnt[rr] = row_cnt.get(rr, 0) + 1
        col_cnt[rc] = col_cnt.get(rc, 0) + 1
        if row_cnt[rr] > 6:
            return False, "row_size>6"
        if col_cnt[rc] > 6:
            return False, "col_size>6"

    return True, "ok"


def run_part_a2_bifid6(grids: list[tuple[str, str]]) -> dict:
    """Run fixed-grid 6x6 Bifid sweep and exact 6x6 Union-Find check across p = 2..97."""
    schedules = {p: bifid6_schedule(CT_IDS, p) for p in range(2, N_LEN + 1)}

    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None
    total_fixed = 0

    for gname, gstr in grids:
        grid36 = gstr + "0123456789"
        grid_ids = [CHAR36_TO_ID[c] for c in grid36]
        coord = [0] * 72
        for pos, cid in enumerate(grid_ids):
            coord[cid * 2] = pos // 6
            coord[cid * 2 + 1] = pos % 6

        for p in range(2, N_LEN + 1):
            u0, u1 = schedules[p]
            pt_ids = [grid_ids[coord[u0[i]] * 6 + coord[u1[i]]] for i in range(N_LEN)]
            cribs = sum(1 for pos, tid in CRIB_ITEMS if pt_ids[pos] == tid)
            total_fixed += 1
            if cribs >= best_crib:
                pt_str = "".join(ALPHA36[c] for c in pt_ids)
                alpha_only = "".join(c for c in pt_str if c.isalpha())
                ioc = index_of_coincidence(alpha_only) if len(alpha_only) >= 2 else 0.0
                if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                    best_crib = cribs
                    best_ioc = ioc
                    best_rec = {
                        "grid": gname + "+0..9",
                        "period": p,
                        "cribs": cribs,
                        "ioc": ioc,
                        "n_digits": sum(1 for c in pt_ids if c >= 26),
                        "pt": pt_str,
                    }

    exact_feasible: list[int] = []
    reasons: dict[str, int] = {}
    for p in range(2, N_LEN + 1):
        ok, reason = check_bifid6_exact(CT_IDS, CRIB_ITEMS, p)
        reasons[reason] = reasons.get(reason, 0) + 1
        if ok:
            exact_feasible.append(p)

    return {
        "fixed_tested": total_fixed,
        "fixed_crib_best": best_crib,
        "fixed_ioc_best": best_ioc,
        "fixed_best_rec": best_rec,
        "exact_tested": N_LEN - 1,
        "exact_feasible_periods": exact_feasible,
        "exact_reasons": reasons,
    }


# =============================================================================
# PART B: Fractionated Morse
# =============================================================================
def encode_morse_word(word: str) -> str:
    """Encode letters (and optional space -> extra x) to Morse with 'x' separators."""
    parts: list[str] = []
    for ch in word:
        if ch == " ":
            parts.append("")
        else:
            parts.append(MORSE_ENCODE[ch])
    return "x".join(parts)


def all_26_trigrams(order: str = ".-x") -> list[str]:
    """Return the 26 non-'xxx' trigrams in the specified symbol ordering."""
    trigrams: list[str] = []
    for a in order:
        for b in order:
            for c in order:
                t = a + b + c
                if t != "xxx":
                    trigrams.append(t)
    return trigrams


def fractionated_morse_encrypt(pt: str, key26: str, order: str = ".-x") -> str:
    """Encrypt plaintext using Fractionated Morse with 26-letter key."""
    morse = encode_morse_word(pt)
    while len(morse) % 3 != 0:
        morse += "x"
    trigrams = all_26_trigrams(order)
    tri_to_ch = {t: key26[i] for i, t in enumerate(trigrams)}
    return "".join(tri_to_ch[morse[i : i + 3]] for i in range(0, len(morse), 3))


def fractionated_morse_decrypt(ct: str, key26: str, order: str = ".-x") -> tuple[str, str, int, int]:
    """Decrypt Fractionated Morse ciphertext.

    Returns (decoded_text, morse_stream, valid_tokens, total_tokens).
    """
    trigrams = all_26_trigrams(order)
    ch_to_tri = {key26[i]: t for i, t in enumerate(trigrams)}
    stream = "".join(ch_to_tri[ch] for ch in ct)
    tokens = [tok for tok in stream.split("x") if tok]
    decoded: list[str] = []
    valid = 0
    for tok in tokens:
        if tok in MORSE_DECODE:
            decoded.append(MORSE_DECODE[tok])
            valid += 1
        else:
            decoded.append("?")
    return "".join(decoded), stream, valid, len(tokens)


def check_morse_offset_constraints(
    ct_ids: list[int],
    segments: list[tuple[int, str]],
) -> tuple[bool, list[list[str | None]] | None]:
    """Check if given (start_trit_offset, morse_str) segments are consistent with
    SOME 26-letter Fractionated Morse bijection on ct_ids.

    Checks:
      1. Consistency: same ciphertext letter must agree at every constrained trit pos.
      2. No 'xxx' trigram.
      3. Injectivity: no two distinct ciphertext letters can have the same complete
         3-trit trigram.
    """
    # partial[ch] = [t0, t1, t2] where each entry is None or in {'.', '-', 'x'}
    partial: list[list[str | None]] = [[None, None, None] for _ in range(26)]

    for offset, mstr in segments:
        for idx, sym in enumerate(mstr):
            pos = offset + idx
            ct_idx = pos // 3
            trit_idx = pos % 3
            cid = ct_ids[ct_idx]
            cur = partial[cid][trit_idx]
            if cur is None:
                partial[cid][trit_idx] = sym
            elif cur != sym:
                return False, None

    # Check no 'xxx' and distinctness of complete trigrams
    used_full: set[tuple[str, str, str]] = set()
    for cid in range(26):
        p = partial[cid]
        if p[0] is not None and p[1] is not None and p[2] is not None:
            tri = (p[0], p[1], p[2])
            if tri == ("x", "x", "x"):
                return False, None
            if tri in used_full:
                return False, None
            used_full.add(tri)

    return True, partial


def check_global_morse_validity(ct_ids: list[int], partial: list[list[str | None]]) -> tuple[bool, str]:
    """Apply forced partial trits to ALL 97 ciphertext letters (291 trits) and check
    for immediate International Morse syntax contradictions:
      - 'xxx' anywhere in the 291-trit stream
      - 5 or more consecutive non-'x' ('.'/'-') symbols anywhere
      - Any complete token bounded by 'x' (or stream edges) with no '?' that is
        NOT a valid A-Z Morse letter.
    """
    stream: list[str] = []
    for cid in ct_ids:
        p = partial[cid]
        stream.append(p[0] if p[0] is not None else "?")
        stream.append(p[1] if p[1] is not None else "?")
        stream.append(p[2] if p[2] is not None else "?")

    s = "".join(stream)
    if "xxx" in s:
        return False, "has_xxx"

    # Check runs of non-'x' symbols ('.' or '-')
    n = len(s)
    i = 0
    while i < n:
        if s[i] in ".-":
            j = i
            while j < n and s[j] in ".-":
                j += 1
            run_len = j - i
            if run_len >= 5:
                return False, "run>=5"
            left_x = (i == 0) or (s[i - 1] == "x")
            right_x = (j == n) or (s[j] == "x")
            if left_x and right_x:
                tok = s[i:j]
                if tok not in MORSE_DECODE:
                    return False, f"invalid_morse:{tok}"
            i = j
        else:
            i += 1

    return True, "ok"


def run_part_b_fractionated_morse(grids: list[tuple[str, str]]) -> dict:
    """Run exact bijection/Morse-validity search + fixed-key sweep for Fractionated Morse."""
    total_trits = N_LEN * 3  # 291

    # Crib Morse variants: (name, m1, m2)
    variants = [
        ("unspaced_bounded", "x" + encode_morse_word("EASTNORTHEAST") + "x", "x" + encode_morse_word("BERLINCLOCK") + "x"),
        ("unspaced_raw", encode_morse_word("EASTNORTHEAST"), encode_morse_word("BERLINCLOCK")),
        ("spaced_bounded", "x" + encode_morse_word("EAST NORTHEAST") + "x", "x" + encode_morse_word("BERLIN CLOCK") + "x"),
        ("spaced_raw", encode_morse_word("EAST NORTHEAST"), encode_morse_word("BERLIN CLOCK")),
    ]

    exact_results: dict[str, dict] = {}
    total_pairs_checked = 0

    for vname, m1, m2 in variants:
        l1, l2 = len(m1), len(m2)
        valid_o1 = []
        for o1 in range(total_trits - l1 + 1):
            ok, _ = check_morse_offset_constraints(CT_IDS, [(o1, m1)])
            if ok:
                valid_o1.append(o1)

        valid_o2 = []
        for o2 in range(total_trits - l2 + 1):
            ok, _ = check_morse_offset_constraints(CT_IDS, [(o2, m2)])
            if ok:
                valid_o2.append(o2)

        joint_bijection_ok = 0
        joint_global_morse_ok = 0
        joint_len97_ok = 0
        survivor_samples: list[dict] = []

        for o1 in valid_o1:
            for o2 in valid_o2:
                if o1 + l1 > o2:
                    continue
                total_pairs_checked += 1
                ok, partial = check_morse_offset_constraints(CT_IDS, [(o1, m1), (o2, m2)])
                if not ok or partial is None:
                    continue
                joint_bijection_ok += 1
                g_ok, g_reason = check_global_morse_validity(CT_IDS, partial)
                if g_ok:
                    joint_global_morse_ok += 1
                    # Check 97-char length budget: >=21 letters before o1 (min 42 trits),
                    # >=29 letters between o1+l1 and o2 (min 58 trits), >=23 letters after (min 46 trits)
                    len97_ok = (o1 >= 42) and ((o2 - (o1 + l1)) >= 58) and ((total_trits - (o2 + l2)) >= 46)
                    if len97_ok:
                        joint_len97_ok += 1
                    if len(survivor_samples) < 5:
                        n_full = sum(1 for p in partial if None not in p)
                        n_any = sum(1 for p in partial if any(x is not None for x in p))
                        survivor_samples.append(
                            {"o1": o1, "o2": o2, "full_letters": n_full, "touched_letters": n_any, "len97_ok": len97_ok}
                        )

        exact_results[vname] = {
            "len_m1": l1,
            "len_m2": l2,
            "valid_o1": len(valid_o1),
            "valid_o2": len(valid_o2),
            "joint_bijection_ok": joint_bijection_ok,
            "joint_global_morse_ok": joint_global_morse_ok,
            "joint_len97_ok": joint_len97_ok,
            "survivors": survivor_samples,
        }

    # Fixed-key sweep
    orders = [".-x", "-.x", "x.-"]
    fixed_tested = 0
    best_fixed: dict | None = None
    best_score = -1e9

    for gname, gstr in grids:
        for order in orders:
            dec, _, valid, total = fractionated_morse_decrypt(K4_CIPHERTEXT, gstr, order)
            fixed_tested += 1
            alpha = "".join(c for c in dec if c.isalpha())
            valid_ratio = valid / total if total else 0.0
            ioc = index_of_coincidence(alpha) if len(alpha) >= 10 else 0.0
            has_c1 = "EASTNORTHEAST" in alpha
            has_c2 = "BERLINCLOCK" in alpha
            # Partial substring match score
            score = (1000 if has_c1 else 0) + (1000 if has_c2 else 0) + valid_ratio * 10.0 + ioc * 50.0
            if score > best_score:
                best_score = score
                best_fixed = {
                    "key": gname,
                    "order": order,
                    "valid_ratio": valid_ratio,
                    "valid": valid,
                    "total": total,
                    "ioc": ioc,
                    "has_c1": has_c1,
                    "has_c2": has_c2,
                    "decoded": dec[:90],
                }

    return {
        "exact_pairs_checked": total_pairs_checked,
        "exact_variants": exact_results,
        "fixed_tested": fixed_tested,
        "fixed_best": best_fixed,
    }


# =============================================================================
# PART C1: Dual-Period 2D Nihilist (2x13 Mod-2 / Mod-13 Coordinate Addition)
# =============================================================================
def run_part_c1_nihilist_2d(grids: list[tuple[str, str]]) -> dict:
    """Test 2x13 Polybius coordinate addition with independent periods p_r, p_c in 1..20."""
    max_p = 20
    # Constrained periods where residues collide heavily: p_r <= 12, p_c <= 12
    best_constrained_crib = -1
    best_constrained_ioc = -1.0
    best_constrained_rec: dict | None = None
    exact_24_constrained: list[dict] = []
    exact_24_any: list[dict] = []
    total_tested = 0

    for gname, gstr in grids:
        grid_ids = [CHAR_TO_ID[c] for c in gstr]
        row_of = [0] * 26
        col_of = [0] * 26
        for idx, cid in enumerate(grid_ids):
            row_of[cid] = idx // 13
            col_of[cid] = idx % 13

        ct_r = [row_of[c] for c in CT_IDS]
        ct_c = [col_of[c] for c in CT_IDS]

        # Precompute best key & match mask per p_r (mod 2) and per p_c (mod 13)
        r_matches: dict[int, tuple[int, list[int]]] = {}
        for pr in range(1, max_p + 1):
            buckets: list[list[int]] = [[] for _ in range(pr)]
            for pos, pid in CRIB_ITEMS:
                buckets[pos % pr].append((ct_r[pos] - row_of[pid]) % 2)
            kr = [0] * pr
            matched = 0
            for b_idx, vals in enumerate(buckets):
                if not vals:
                    continue
                c0 = vals.count(0)
                c1 = len(vals) - c0
                if c1 > c0:
                    kr[b_idx] = 1
                    matched += c1
                else:
                    kr[b_idx] = 0
                    matched += c0
            r_matches[pr] = (matched, kr)

        c_matches: dict[int, tuple[int, list[int]]] = {}
        for pc in range(1, max_p + 1):
            buckets_c: list[list[int]] = [[] for _ in range(pc)]
            for pos, pid in CRIB_ITEMS:
                buckets_c[pos % pc].append((ct_c[pos] - col_of[pid]) % 13)
            kc = [0] * pc
            matched = 0
            for b_idx, vals in enumerate(buckets_c):
                if not vals:
                    continue
                counts = [0] * 13
                for v in vals:
                    counts[v] += 1
                best_v = max(range(13), key=lambda x: counts[x])
                kc[b_idx] = best_v
                matched += counts[best_v]
            c_matches[pc] = (matched, kc)

        for pr in range(1, max_p + 1):
            rm, kr = r_matches[pr]
            for pc in range(1, max_p + 1):
                cm, kc = c_matches[pc]
                total_tested += 1
                # Upper bound on exact letter matches is min(rm, cm)
                if pr <= 12 and pc <= 12:
                    if min(rm, cm) < best_constrained_crib and not (rm == 24 and cm == 24):
                        continue
                    # Compute exact letter matches
                    exact = sum(
                        1
                        for pos, pid in CRIB_ITEMS
                        if ((ct_r[pos] - kr[pos % pr]) % 2 == row_of[pid])
                        and ((ct_c[pos] - kc[pos % pc]) % 13 == col_of[pid])
                    )
                    if exact >= best_constrained_crib or exact == 24:
                        pt_ids = [
                            grid_ids[((ct_r[i] - kr[i % pr]) % 2) * 13 + ((ct_c[i] - kc[i % pc]) % 13)]
                            for i in range(N_LEN)
                        ]
                        pt_str = "".join(STD_ALPHABET[c] for c in pt_ids)
                        ioc = index_of_coincidence(pt_str)
                        rec = {
                            "grid": gname,
                            "pr": pr,
                            "pc": pc,
                            "cribs": exact,
                            "ioc": ioc,
                            "mll": monogram_log_likelihood(pt_str),
                            "pt": pt_str,
                        }
                        if exact == 24:
                            exact_24_constrained.append(rec)
                        if exact > best_constrained_crib or (exact == best_constrained_crib and ioc > best_constrained_ioc):
                            best_constrained_crib = exact
                            best_constrained_ioc = ioc
                            best_constrained_rec = rec
                else:
                    if rm == 24 and cm == 24:
                        pt_ids = [
                            grid_ids[((ct_r[i] - kr[i % pr]) % 2) * 13 + ((ct_c[i] - kc[i % pc]) % 13)]
                            for i in range(N_LEN)
                        ]
                        pt_str = "".join(STD_ALPHABET[c] for c in pt_ids)
                        ioc = index_of_coincidence(pt_str)
                        exact_24_any.append(
                            {"grid": gname, "pr": pr, "pc": pc, "cribs": 24, "ioc": ioc, "pt": pt_str}
                        )

    exact_24_any.sort(key=lambda r: r["ioc"], reverse=True)
    return {
        "total_tested": total_tested,
        "constrained_crib_best": best_constrained_crib,
        "constrained_ioc_best": best_constrained_ioc,
        "constrained_best_rec": best_constrained_rec,
        "exact_24_constrained_count": len(exact_24_constrained),
        "exact_24_unconstrained_count": len(exact_24_any),
        "exact_24_unconstrained_best_ioc": exact_24_any[0] if exact_24_any else None,
    }


# =============================================================================
# PART C2: Straddling Checkerboard + Mod-10 Periodic / VIC Chain-Addition
# =============================================================================
def build_checkerboard(top8: str, esc: tuple[int, int], base_alpha: str) -> tuple[dict[str, str], dict[str, str]]:
    """Build Straddling Checkerboard encode/decode tables for 26 letters."""
    e1, e2 = esc
    enc: dict[str, str] = {}
    dec: dict[str, str] = {}
    single_digits = [d for d in range(10) if d not in (e1, e2)]
    used = set(top8)
    for d, ch in zip(single_digits, top8):
        code = str(d)
        enc[ch] = code
        dec[code] = ch
    rem = [ch for ch in base_alpha if ch not in used]
    # 18 remaining letters -> 10 in e1 row, 8 in e2 row
    for idx, ch in enumerate(rem):
        code = f"{e1}{idx}" if idx < 10 else f"{e2}{idx - 10}"
        enc[ch] = code
        dec[code] = ch
    return enc, dec


def decode_checkerboard_digits(digs: list[int], esc: tuple[int, int], dec: dict[str, str]) -> tuple[str, int]:
    """Decode digit stream through checkerboard; returns (text, invalid_count)."""
    e1, e2 = esc
    out: list[str] = []
    invalid = 0
    i = 0
    n = len(digs)
    while i < n:
        d = digs[i]
        if d == e1 or d == e2:
            if i + 1 < n:
                code = f"{d}{digs[i + 1]}"
                if code in dec:
                    out.append(dec[code])
                else:
                    invalid += 1
                i += 2
            else:
                invalid += 1
                i += 1
        else:
            out.append(dec[str(d)])
            i += 1
    return "".join(out), invalid


def run_part_c2_straddling_checkerboard() -> dict:
    """Test Straddling Checkerboard + Mod-10 repeating key (p=1..12) and VIC chain addition."""
    top8_list = ["ETAONRIS", "ASINTOER", "ESTONARI", "KRYPTOSA", "EARIOTNS"]
    esc_list = [(2, 6), (3, 7), (8, 9)]
    bases = [("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)]

    total_boards = 0
    total_checks = 0
    periodic_hits: list[dict] = []
    vic_hits: list[dict] = []
    best_periodic_ioc = -1.0
    best_periodic_rec: dict | None = None

    for top8 in top8_list:
        for esc in esc_list:
            for bname, balpha in bases:
                total_boards += 1
                enc, dec = build_checkerboard(top8, esc, balpha)
                c_digs = [int(d) for ch in K4_CIPHERTEXT for d in enc[ch]]
                p1_digs = [int(d) for ch in "EASTNORTHEAST" for d in enc[ch]]
                l1 = len(p1_digs)
                n_c = len(c_digs)

                for o1 in range(n_c - l1 + 1):
                    k1 = [(c_digs[o1 + j] - p1_digs[j]) % 10 for j in range(l1)]
                    # 1. Check periodic mod-10 key p = 1..10 (since l1 is ~16-20, p<=10 has >=6 checks)
                    for p in range(1, 11):
                        total_checks += 1
                        if all(k1[j] == k1[j % p] for j in range(p, l1)):
                            # Reconstruct full periodic key aligned to o1
                            key_p = [0] * p
                            for j in range(p):
                                key_p[(o1 + j) % p] = k1[j]
                            pt_digs = [(c_digs[i] - key_p[i % p]) % 10 for i in range(n_c)]
                            pt_str, inv = decode_checkerboard_digits(pt_digs, esc, dec)
                            has_c2 = "BERLINCLOCK" in pt_str
                            ioc = index_of_coincidence(pt_str) if len(pt_str) >= 10 else 0.0
                            rec = {
                                "board": f"{top8}/{esc}/{bname}",
                                "o1": o1,
                                "period": p,
                                "has_berlinclock": has_c2,
                                "invalid_codes": inv,
                                "ioc": ioc,
                                "pt": pt_str[:80],
                            }
                            if has_c2:
                                periodic_hits.append(rec)
                            if ioc > best_periodic_ioc:
                                best_periodic_ioc = ioc
                                best_periodic_rec = rec

                    # 2. Check VIC-style lag recurrence k[t] = (k[t-a] + k[t-b]) mod 10 for 1 <= a < b <= 6
                    for a in range(1, 6):
                        for b in range(a + 1, 7):
                            total_checks += 1
                            if all(k1[t] == (k1[t - a] + k1[t - b]) % 10 for t in range(b, l1)):
                                # Extend forward from o1 to end of c_digs and check for BERLINCLOCK
                                k_fwd = list(k1)
                                while o1 + len(k_fwd) < n_c:
                                    k_fwd.append((k_fwd[-a] + k_fwd[-b]) % 10)
                                pt_digs = [(c_digs[o1 + j] - k_fwd[j]) % 10 for j in range(len(k_fwd))]
                                pt_str, inv = decode_checkerboard_digits(pt_digs, esc, dec)
                                if "BERLINCLOCK" in pt_str:
                                    vic_hits.append(
                                        {
                                            "board": f"{top8}/{esc}/{bname}",
                                            "o1": o1,
                                            "lag": (a, b),
                                            "invalid_codes": inv,
                                            "pt": pt_str[:80],
                                        }
                                    )

    return {
        "total_boards": total_boards,
        "total_checks": total_checks,
        "periodic_both_cribs_hits": len(periodic_hits),
        "vic_both_cribs_hits": len(vic_hits),
        "best_periodic_rec": best_periodic_rec,
    }


# =============================================================================
# Self-Verification (Synthetic Positive Tests)
# =============================================================================
def verify_implementations() -> None:
    rng = random.Random(42)
    synth_pt_list = [STD_ALPHABET[rng.randrange(26)] for _ in range(N_LEN)]
    for pos, ch in CRIB_CHARS.items():
        synth_pt_list[pos] = ch
    synth_pt = "".join(synth_pt_list)

    # 1. Verify 2x13 Rectangular Bifid round-trip & exact UF check
    for mode in ("shift_col", "shift_row", "rev_col", "rev_row"):
        for p in (5, 11, 24, 97):
            s = 3 % p if p > 3 else 1
            ct = rect_bifid_encrypt(synth_pt, KRYPTOS_ALPHABET, p, mode, s)
            ct_ids = [CHAR_TO_ID[c] for c in ct]
            row_src, col_src = rect_bifid_maps(N_LEN, p, mode, s)
            ok, reason = check_rect_bifid_exact_2x13(ct_ids, CRIB_ITEMS, row_src, col_src)
            assert ok, f"False negative on synthetic 2x13 Bifid ({mode}, p={p}): {reason}"

            grid_ids = [CHAR_TO_ID[c] for c in KRYPTOS_ALPHABET]
            row_of = [0] * 26
            col_of = [0] * 26
            for idx, cid in enumerate(grid_ids):
                row_of[cid] = idx // 13
                col_of[cid] = idx % 13
            dec_ids = rect_bifid_decrypt_fast(ct_ids, grid_ids, row_of, col_of, row_src, col_src)
            assert "".join(STD_ALPHABET[c] for c in dec_ids) == synth_pt

    # 2. Verify 6x6 Bifid exact UF check (on a synthetic PT whose CT stays in A-Z if using 6x6)
    grid36 = KRYPTOS_ALPHABET + "0123456789"
    for p in (5, 13, 97):
        ct = bifid6_encrypt(synth_pt, grid36, p)
        # Only test exact UF when CT happens to stay in A-Z, or remap synth_pt into first 24 cells (4x6)
        small_pt_list = [KRYPTOS_ALPHABET[rng.randrange(24)] for _ in range(N_LEN)]
        for pos, ch in CRIB_CHARS.items():
            small_pt_list[pos] = ch
        # Ensure all crib chars are in first 4 rows of a custom grid so CT stays in A-Z
        crib_set = sorted(set(CRIB_CHARS.values()))
        rest = [c for c in STD_ALPHABET if c not in crib_set]
        g36_safe = "".join(crib_set + rest) + "0123456789"
        pt_safe = "".join(g36_safe[rng.randrange(18)] for _ in range(N_LEN))
        pt_safe_l = list(pt_safe)
        for pos, ch in CRIB_CHARS.items():
            pt_safe_l[pos] = ch
        pt_safe = "".join(pt_safe_l)
        ct_safe = bifid6_encrypt(pt_safe, g36_safe, p)
        if all(c in CHAR_TO_ID for c in ct_safe):
            ok, reason = check_bifid6_exact([CHAR_TO_ID[c] for c in ct_safe], CRIB_ITEMS, p)
            assert ok, f"False negative on synthetic 6x6 Bifid p={p}: {reason}"

    # 3. Verify Fractionated Morse round-trip & exact bijection + global Morse check
    fm_pt = "ATTACKATDAWN" + "EASTNORTHEAST" + "MIDDLETEXTHERE" + "BERLINCLOCK" + "ENDNOW"
    fm_ct = fractionated_morse_encrypt(fm_pt, KRYPTOS_ALPHABET)
    dec_txt, _, valid, total = fractionated_morse_decrypt(fm_ct, KRYPTOS_ALPHABET)
    assert dec_txt == fm_pt and valid == total
    fm_ct_ids = [CHAR_TO_ID[c] for c in fm_ct]
    m_full = encode_morse_word(fm_pt)
    m1 = "x" + encode_morse_word("EASTNORTHEAST") + "x"
    m2 = "x" + encode_morse_word("BERLINCLOCK") + "x"
    o1 = m_full.index(m1)
    o2 = m_full.index(m2)
    ok, partial = check_morse_offset_constraints(fm_ct_ids, [(o1, m1), (o2, m2)])
    assert ok and partial is not None, "False negative on synthetic Fractionated Morse"
    g_ok, g_reason = check_global_morse_validity(fm_ct_ids, partial)
    assert g_ok, f"False negative on synthetic global Morse check: {g_reason}"


def main() -> None:
    t0 = time.perf_counter()
    verify_implementations()
    t_ver = time.perf_counter() - t0
    print(f"[Self-verification passed in {t_ver:.2f}s]")

    grids = build_keyword_grids()
    print(f"Loaded {len(grids)} unique 26-letter grids (STD, KRYPTOS, + 20 keywords).\n")

    # Part A1
    t1 = time.perf_counter()
    res_a1 = run_part_a1_rect_bifid(grids)
    dt_a1 = time.perf_counter() - t1
    print(f"=== A1. 2x13 & 13x2 Rectangular Bifid ({dt_a1:.2f}s) ===")
    print(f"  Fixed-grid tested: {res_a1['fixed_tested']:,} | crib_best: {res_a1['fixed_crib_best']}/24 | ioc: {res_a1['fixed_ioc_best']:.5f}")
    if res_a1["fixed_best_rec"]:
        r = res_a1["fixed_best_rec"]
        print(f"  Best fixed: grid={r['grid']} p={r['period']} mode={r['mode']} cribs={r['cribs']}/24 IoC={r['ioc']:.5f} PT={r['pt'][:50]}...")
    print(f"  Exact 26! UF tested: {res_a1['exact_tested']:,} (all p=2..97, all s=1..p-1, shift_col/shift_row/rev)")
    print(f"  Exact 26! feasible (p, mode, s): {res_a1['exact_feasible_count']} | reasons={res_a1['exact_reasons']}")
    if res_a1["exact_feasible_samples"]:
        print(f"  Feasible samples: {res_a1['exact_feasible_samples']}")
    print()

    # Part A2
    t2 = time.perf_counter()
    res_a2 = run_part_a2_bifid6(grids)
    dt_a2 = time.perf_counter() - t2
    print(f"=== A2. 6x6 Extended Delastelle Bifid ({dt_a2:.2f}s) ===")
    print(f"  Fixed-grid tested: {res_a2['fixed_tested']:,} | crib_best: {res_a2['fixed_crib_best']}/24 | ioc: {res_a2['fixed_ioc_best']:.5f}")
    if res_a2["fixed_best_rec"]:
        r = res_a2["fixed_best_rec"]
        print(f"  Best fixed: grid={r['grid']} p={r['period']} cribs={r['cribs']}/24 IoC={r['ioc']:.5f} digits={r['n_digits']}")
    print(f"  Exact 6x6 UF tested: {res_a2['exact_tested']} (p=2..97)")
    print(f"  Exact 6x6 feasible periods ({len(res_a2['exact_feasible_periods'])}): {res_a2['exact_feasible_periods'][:15]}")
    print(f"  Reasons: {res_a2['exact_reasons']}\n")

    # Part B
    t3 = time.perf_counter()
    res_b = run_part_b_fractionated_morse(grids)
    dt_b = time.perf_counter() - t3
    print(f"=== B. Fractionated Morse ({dt_b:.2f}s) ===")
    print(f"  Exact 26! joint (o1, o2) pairs checked: {res_b['exact_pairs_checked']:,}")
    for vname, vd in res_b["exact_variants"].items():
        print(
            f"  [{vname}] L1={vd['len_m1']}, L2={vd['len_m2']} | "
            f"single valid o1={vd['valid_o1']}, o2={vd['valid_o2']} | "
            f"joint_bijection={vd['joint_bijection_ok']} | "
            f"global_morse_ok={vd['joint_global_morse_ok']} | "
            f"len97_ok={vd['joint_len97_ok']}"
        )
        if vd["survivors"]:
            print(f"    survivors: {vd['survivors']}")
    print(f"  Fixed-key tested: {res_b['fixed_tested']} | best: {res_b['fixed_best']}\n")

    # Part C1
    t4 = time.perf_counter()
    res_c1 = run_part_c1_nihilist_2d(grids)
    dt_c1 = time.perf_counter() - t4
    print(f"=== C1. Dual-Period 2D Nihilist 2x13 ({dt_c1:.2f}s) ===")
    print(f"  Tested (grid x pr x pc): {res_c1['total_tested']:,}")
    print(f"  Constrained (pr,pc<=12) crib_best: {res_c1['constrained_crib_best']}/24 | exact_24: {res_c1['exact_24_constrained_count']}")
    if res_c1["constrained_best_rec"]:
        r = res_c1["constrained_best_rec"]
        print(f"  Best constrained: grid={r['grid']} pr={r['pr']} pc={r['pc']} cribs={r['cribs']}/24 IoC={r['ioc']:.5f}")
    print(f"  Unconstrained (pr or pc in 13..20) exact_24 count: {res_c1['exact_24_unconstrained_count']}")
    if res_c1["exact_24_unconstrained_best_ioc"]:
        r = res_c1["exact_24_unconstrained_best_ioc"]
        print(f"  Best unconstrained 24/24 IoC: grid={r['grid']} pr={r['pr']} pc={r['pc']} IoC={r['ioc']:.5f} PT={r['pt'][:50]}...")
    print()

    # Part C2
    t5 = time.perf_counter()
    res_c2 = run_part_c2_straddling_checkerboard()
    dt_c2 = time.perf_counter() - t5
    print(f"=== C2. Straddling Checkerboard + Mod-10 / VIC Chain ({dt_c2:.2f}s) ===")
    print(f"  Boards: {res_c2['total_boards']} | Offset x Key checks: {res_c2['total_checks']:,}")
    print(f"  Periodic mod-10 (p=1..10) both-cribs hits: {res_c2['periodic_both_cribs_hits']}")
    print(f"  VIC chain-addition (1<=a<b<=6) both-cribs hits: {res_c2['vic_both_cribs_hits']}")
    if res_c2["best_periodic_rec"]:
        r = res_c2["best_periodic_rec"]
        print(f"  Best periodic IoC: {r}")

    total_dt = time.perf_counter() - t0
    print(f"\nTotal runtime: {total_dt:.2f}s")


if __name__ == "__main__":
    main()
