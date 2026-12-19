"""Experiment H24: Two-Stage Hybrid (Playfair / Bifid / Trifid / Four-Square x Polyalphabetic).

Why single-layer fractionation/polygraphic tests (H04, H08, H20) can be bypassed:
  If an inner 25-letter cipher (Playfair, 5x5 Bifid, Two-Square, Four-Square) or
  27-char Trifid or 2x13/13x2 Bifid is applied FIRST, and then an outer
  polyalphabetic layer (Vigenere / Beaufort / Variant Beaufort / Quagmire III) is
  applied SECOND, the final ciphertext has all 26 letters and no single-layer
  Playfair/Bifid/Trifid signatures.

This script peels off a wide set of outer polyalphabetic layers:
  - 70+ Kryptos & historical keywords x {STD, KRYPTOS} x {Vigenere, Beaufort, Variant Beaufort}
  - All 26 Caesar shifts over STD and KRYPTOS, plus Atbash over STD and KRYPTOS
and runs three exact analyses on the resulting intermediate ciphertext:

  A. Outer Polyalphabetic -> Inner 25-letter Cipher (Playfair / Two-Square / Four-Square / 5x5 Bifid):
     - Necessary 25-letter invariant filter: peeling off the outer layer MUST reduce
       K4 from 26 unique letters to <= 25 unique letters.
     - For EVERY outer layer with <= 25 unique letters, checks:
       * Playfair (offset 0, 1): zero doubled CT digrams across all 48 pairs,
         no fixed-position crib letters, digram bijection.
       * Two-Square (offset 0, 1, direct & swapped): component size <= 5 + bijection.
       * Four-Square (offset 0, 1): digram bijection + row/col fanout <= 5.
       * 5x5 Bifid (p = 2..97): exact Union-Find coordinate-constraint solver over all 25! grids.
     - Fixed-grid 5x5 Playfair and 5x5 Bifid decryption sweep on <= 25 survivors.

  B. Outer Polyalphabetic -> Inner 27-char Trifid (p = 3..97):
     - Exact H08-style Union-Find 3-trit coordinate constraint solver across ALL
       outer layers x p = 3..97 (over ALL 27! cubes), checking cube bijection,
       2D pair capacity (<= 3), and 1D coordinate capacity (<= 9).
     - Fixed-cube decryption sweep over key periods for concrete crib_best & IoC.

  C. Outer Polyalphabetic -> Inner 2x13 / 13x2 Rectangular Bifid (p = 2..97):
     - Exact H20-style Union-Find constraint solver across ALL outer layers x
       p = 2..97 x {shift_col(1, p-1), shift_row(1, p-1), rev_col, rev_row}
       (over ALL 26! grids).
     - Fixed-grid decryption sweep over key periods for concrete crib_best & IoC.
"""

from __future__ import annotations

from collections import defaultdict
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
    beaufort_decrypt,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)

N_LEN = len(K4_CIPHERTEXT)
CHAR_TO_ID = {ch: i for i, ch in enumerate(STD_ALPHABET)}
CRIB_ITEMS = sorted((pos, CHAR_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
CRIB_POSITIONS = [pos for pos, _ in CRIB_ITEMS]
CRIB_LETTER_IDS = {cid for _, cid in CRIB_ITEMS}
CRIB_LETTER_SET = set(CRIB_CHARS.values())
TOTAL_CRIBS = len(CRIB_ITEMS)

EXTRA_CHAR = "#"
ALPHA27 = STD_ALPHABET + EXTRA_CHAR

# 70+ Kryptos & historical keywords (all uppercase A-Z, length >= 2)
KEYWORDS: list[str] = [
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
    "EAST",
    "NORTH",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "EGYPT",
    "CARTER",
    "WEBSTER",
    "CIA",
    "VIRGINIA",
    "SCULPTURE",
    "COPPER",
    "GRANITE",
    "PETRIFIED",
    "WOOD",
    "WATER",
    "POOL",
    "MORSE",
    "CODE",
    "ILLUSION",
    "NUANCE",
    "IQLUSION",
    "DESPARATLY",
    "SLOWLY",
    "TREMBLING",
    "BREACH",
    "CANDLE",
    "FLAME",
    "CHAMBER",
    "TOMB",
    "TUTANKHAMUN",
    "PHARAOH",
    "CAIRO",
    "LUXOR",
    "VALLEY",
    "KINGS",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "WALL",
    "CHECKPOINT",
    "CHARLIE",
    "COLDWAR",
    "SECRET",
    "BURIED",
    "UNDERGROUND",
    "COORDINATES",
    "MAGNETIC",
    "DEFLECTION",
    "LAYER",
    "TWO",
    "POINT",
    "WHATSTHEPOINT",
    "MATRIX",
    "MASK",
    "CIPHER",
    "DECODE",
    "QUAGMIRE",
    "VIGENERE",
    "BEAUFORT",
    "PLAYFAIR",
    "BIFID",
    "TRIFID",
    "DELASTELLE",
    "WHEATSTONE",
    "ANTIPODES",
    "CYRILLIC",
    "PROJECTOR",
    "LUCID",
    "MEMORY",
    "SHADOWFORCES",
    "VIRTUAL",
    "INVISIBLE",
    "DIGETAL",
    "INTERPRETATU",
    "TISR",
    "SOS",
    "DYAHR",
    "ENDYAHR",
    "IDBYROWS",
]

KEY_PERIODS = [5, 7, 8, 9, 10, 11, 13, 14, 17, 24, 97]


# =============================================================================
# Outer Polyalphabetic Layer Generator
# =============================================================================
def build_outer_layers(ct: str) -> tuple[list[tuple[str, str, list[int]]], int]:
    """Generate peeled intermediate ciphertexts for all outer polyalphabetic layers.

    Returns (unique_layers, raw_configs_generated) where each item in unique_layers
    is (label, mid_str, mid_ids).
    """
    layers: list[tuple[str, str, list[int]]] = []
    seen_mid: dict[str, str] = {}
    raw_count = 0

    def add_layer(label: str, mid: str) -> None:
        nonlocal raw_count
        raw_count += 1
        if mid not in seen_mid:
            seen_mid[mid] = label
            layers.append((label, mid, [CHAR_TO_ID[c] for c in mid]))

    # 1. All 26 Caesar shifts over STD and KRYPTOS
    for aname, alpha in (("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)):
        for shift in range(26):
            mid = vigenere_decrypt(ct, alpha[shift], alpha)
            add_layer(f"CAESAR({aname},s={shift})", mid)

    # 2. Atbash over STD and KRYPTOS
    for aname, alpha in (("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)):
        rev = alpha[::-1]
        trans = str.maketrans(alpha, rev)
        add_layer(f"ATBASH({aname})", ct.translate(trans))

    # 3. Keywords x {STD, KRYPTOS} x {Vig, Beau, Var}
    for kw in KEYWORDS:
        for aname, alpha in (("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)):
            add_layer(f"VIG({aname},{kw})", vigenere_decrypt(ct, kw, alpha))
            add_layer(f"BEAU({aname},{kw})", beaufort_decrypt(ct, kw, alpha))
            add_layer(f"VAR({aname},{kw})", variant_beaufort_decrypt(ct, kw, alpha))

    return layers, raw_count


# =============================================================================
# PART A: 25-Letter Inner Ciphers (Playfair / Two-Square / Four-Square / 5x5 Bifid)
# =============================================================================
def check_polygraphic_25(mid: str, missing_set: set[str]) -> dict:
    """Check Playfair, Two-Square, and Four-Square necessary invariants for offset=0,1."""
    res = {
        "playfair_ok_offsets": [],
        "twosquare_ok_offsets": [],
        "foursquare_ok_offsets": [],
    }
    crib_has_missing = bool(missing_set & CRIB_LETTER_SET)

    for offset in (0, 1):
        # 1. All 48 digrams in mid for Playfair doubled-CT check (holds unconditionally)
        doubled_ct_count = 0
        for s in range(offset, N_LEN - 1, 2):
            if mid[s] == mid[s + 1]:
                doubled_ct_count += 1

        # Complete crib digrams
        digrams: list[tuple[int, str, str]] = []
        for s in range(offset, N_LEN - 1, 2):
            if s in CRIB_CHARS and (s + 1) in CRIB_CHARS:
                digrams.append((s, CRIB_CHARS[s] + CRIB_CHARS[s + 1], mid[s : s + 2]))

        # Filter digrams not touching any missing letter (conservative when crib_has_missing)
        clean_digrams = (
            [d for d in digrams if d[1][0] not in missing_set and d[1][1] not in missing_set]
            if crib_has_missing
            else digrams
        )

        # Digram bijection check
        pt_to_ct: dict[str, str] = {}
        ct_to_pt: dict[str, str] = {}
        bijection_ok = True
        for _, pt, ct in clean_digrams:
            if pt in pt_to_ct and pt_to_ct[pt] != ct:
                bijection_ok = False
                break
            if ct in ct_to_pt and ct_to_pt[ct] != pt:
                bijection_ok = False
                break
            pt_to_ct[pt] = ct
            ct_to_pt[ct] = pt

        # Playfair check: zero doubled CT in full 97-char mid, bijection, no fixed position P_i == C_i
        pf_fixed = any(pt[0] == ct[0] or pt[1] == ct[1] for _, pt, ct in clean_digrams)
        if doubled_ct_count == 0 and bijection_ok and not pf_fixed:
            res["playfair_ok_offsets"].append(offset)

        # Two-Square check: direct or swapped max component size <= 5 + bijection
        def max_comp(edges: list[tuple[str, str]]) -> int:
            adj: dict[str, set[str]] = defaultdict(set)
            nodes: set[str] = set()
            for u, v in edges:
                nodes.add(u)
                nodes.add(v)
                adj[u].add(v)
                adj[v].add(u)
            seen: set[str] = set()
            best = 0
            for node in nodes:
                if node in seen:
                    continue
                cnt = 0
                stack = [node]
                seen.add(node)
                while stack:
                    cur = stack.pop()
                    cnt += 1
                    for nxt in adj[cur]:
                        if nxt not in seen:
                            seen.add(nxt)
                            stack.append(nxt)
                if cnt > best:
                    best = cnt
            return best

        if bijection_ok:
            d1 = max_comp([(pt[0], ct[0]) for _, pt, ct in clean_digrams])
            d2 = max_comp([(pt[1], ct[1]) for _, pt, ct in clean_digrams])
            s1 = max_comp([(pt[0], ct[1]) for _, pt, ct in clean_digrams])
            s2 = max_comp([(pt[1], ct[0]) for _, pt, ct in clean_digrams])
            if (d1 <= 5 and d2 <= 5) or (s1 <= 5 and s2 <= 5):
                res["twosquare_ok_offsets"].append(offset)

        # Four-Square check: bijection + row/col fanout <= 5
        if bijection_ok:
            p0_c0: dict[str, set[str]] = defaultdict(set)
            p1_c0: dict[str, set[str]] = defaultdict(set)
            p0_c1: dict[str, set[str]] = defaultdict(set)
            p1_c1: dict[str, set[str]] = defaultdict(set)
            for _, pt, ct in clean_digrams:
                p0_c0[pt[0]].add(ct[0])
                p1_c0[pt[1]].add(ct[0])
                p0_c1[pt[0]].add(ct[1])
                p1_c1[pt[1]].add(ct[1])
            ok_fs = (
                all(len(v) <= 5 for v in p0_c0.values())
                and all(len(v) <= 5 for v in p1_c0.values())
                and all(len(v) <= 5 for v in p0_c1.values())
                and all(len(v) <= 5 for v in p1_c1.values())
            )
            if ok_fs:
                res["foursquare_ok_offsets"].append(offset)

    return res


def precompute_bifid5_crib_schedules() -> dict[int, list[tuple[int, int, int, int, int]]]:
    """Precompute crib-only (p_id, c_idx0, d0, c_idx1, d1) for 5x5 Bifid p = 2..97."""
    schedules: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for p in range(2, N_LEN + 1):
        entries: list[tuple[int, int, int, int, int]] = []
        for pos, p_id in CRIB_ITEMS:
            start = (pos // p) * p
            m = min(p, N_LEN - start)
            i = pos - start
            t0 = i
            t1 = m + i
            entries.append((p_id, start + (t0 // 2), t0 % 2, start + (t1 // 2), t1 % 2))
        schedules[p] = entries
    return schedules


def check_bifid5_exact(
    mid_ids: list[int],
    missing_ids: set[int],
    sched: list[tuple[int, int, int, int, int]],
) -> tuple[bool, str]:
    """Exact Union-Find constraint check for ANY 25! 5x5 Bifid square."""
    parent = list(range(52))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p_id, c0, d0, c1, d1 in sched:
        if p_id in missing_ids:
            continue
        # Union row
        a = p_id * 2
        b = mid_ids[c0] * 2 + d0
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
        # Union col
        a = p_id * 2 + 1
        b = mid_ids[c1] * 2 + d1
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seen: set[tuple[int, int]] = set()
    row_cnt: dict[int, int] = {}
    col_cnt: dict[int, int] = {}
    for ch in range(26):
        if ch in missing_ids:
            continue
        rr = find(ch * 2)
        rc = find(ch * 2 + 1)
        pair = (rr, rc)
        if pair in seen:
            return False, "bijection_collision"
        seen.add(pair)
        nr = row_cnt.get(rr, 0) + 1
        if nr > 5:
            return False, "row_size>5"
        row_cnt[rr] = nr
        nc = col_cnt.get(rc, 0) + 1
        if nc > 5:
            return False, "col_size>5"
        col_cnt[rc] = nc

    return True, "ok"


def playfair_decrypt(ct: str, grid25: str, offset: int = 0) -> str:
    """Decrypt Playfair over a 25-char square (unpaired boundary char copied verbatim)."""
    inv = {ch: idx for idx, ch in enumerate(grid25)}
    out = list(ct)
    for s in range(offset, len(ct) - 1, 2):
        a, b = ct[s], ct[s + 1]
        if a not in inv or b not in inv:
            continue
        ia, ib = inv[a], inv[b]
        ra, ca = ia // 5, ia % 5
        rb, cb = ib // 5, ib % 5
        if ra == rb:
            out[s] = grid25[ra * 5 + (ca - 1) % 5]
            out[s + 1] = grid25[rb * 5 + (cb - 1) % 5]
        elif ca == cb:
            out[s] = grid25[((ra - 1) % 5) * 5 + ca]
            out[s + 1] = grid25[((rb - 1) % 5) * 5 + cb]
        else:
            out[s] = grid25[ra * 5 + cb]
            out[s + 1] = grid25[rb * 5 + ca]
    return "".join(out)


def playfair_encrypt(pt: str, grid25: str, offset: int = 0) -> str:
    """Encrypt Playfair over a 25-char square (unpaired boundary char copied verbatim)."""
    inv = {ch: idx for idx, ch in enumerate(grid25)}
    out = list(pt)
    for s in range(offset, len(pt) - 1, 2):
        a, b = pt[s], pt[s + 1]
        ia, ib = inv[a], inv[b]
        ra, ca = ia // 5, ia % 5
        rb, cb = ib // 5, ib % 5
        if ra == rb:
            out[s] = grid25[ra * 5 + (ca + 1) % 5]
            out[s + 1] = grid25[rb * 5 + (cb + 1) % 5]
        elif ca == cb:
            out[s] = grid25[((ra + 1) % 5) * 5 + ca]
            out[s + 1] = grid25[((rb + 1) % 5) * 5 + cb]
        else:
            out[s] = grid25[ra * 5 + cb]
            out[s + 1] = grid25[rb * 5 + ca]
    return "".join(out)


def bifid5_encrypt(pt: str, grid25: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(grid25)}
    out: list[str] = []
    n = len(pt)
    for start in range(0, n, period):
        block = pt[start : start + period]
        m = len(block)
        rows = [inv[ch] // 5 for ch in block]
        cols = [inv[ch] % 5 for ch in block]
        seq = rows + cols
        for k in range(m):
            out.append(grid25[seq[2 * k] * 5 + seq[2 * k + 1]])
    return "".join(out)


def bifid5_decrypt(ct: str, grid25: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(grid25)}
    out: list[str] = []
    n = len(ct)
    for start in range(0, n, period):
        block = ct[start : start + period]
        m = len(block)
        seq: list[int] = []
        for ch in block:
            idx = inv[ch]
            seq.append(idx // 5)
            seq.append(idx % 5)
        rows = seq[0:m]
        cols = seq[m : 2 * m]
        for i in range(m):
            out.append(grid25[rows[i] * 5 + cols[i]])
    return "".join(out)


def sa_playfair_on_survivor(
    mid: str,
    offset: int,
    omit_ch: str,
    restarts: int = 3,
    steps: int = 4000,
    seed: int = 2026,
) -> dict:
    """Fast SA over arbitrary 25-char Playfair squares to test if 22/22 crib digrams are achievable."""
    rng = random.Random(seed)
    base_alpha = STD_ALPHABET.replace(omit_ch, "")
    ch_to_idx = {ch: i for i, ch in enumerate(base_alpha)}

    # Collect complete crib digrams (skipping any touching omit_ch in PT)
    digrams: list[tuple[int, int, int, int]] = []
    for s in range(offset, N_LEN - 1, 2):
        if s in CRIB_CHARS and (s + 1) in CRIB_CHARS:
            p0, p1 = CRIB_CHARS[s], CRIB_CHARS[s + 1]
            c0, c1 = mid[s], mid[s + 1]
            if p0 in ch_to_idx and p1 in ch_to_idx and c0 in ch_to_idx and c1 in ch_to_idx:
                digrams.append((ch_to_idx[c0], ch_to_idx[c1], ch_to_idx[p0], ch_to_idx[p1]))

    def eval_digrams(grid: list[int], pos_of: list[int]) -> int:
        score = 0
        for c0, c1, p0, p1 in digrams:
            ia, ib = pos_of[c0], pos_of[c1]
            ra, ca = ia // 5, ia % 5
            rb, cb = ib // 5, ib % 5
            if ra == rb:
                d0 = grid[ra * 5 + (ca - 1) % 5]
                d1 = grid[rb * 5 + (cb - 1) % 5]
            elif ca == cb:
                d0 = grid[((ra - 1) % 5) * 5 + ca]
                d1 = grid[((rb - 1) % 5) * 5 + cb]
            else:
                d0 = grid[ra * 5 + cb]
                d1 = grid[rb * 5 + ca]
            if d0 == p0:
                score += 1
            if d1 == p1:
                score += 1
        return score

    best_score = -1
    best_grid: list[int] = list(range(25))
    max_possible = len(digrams) * 2

    for _ in range(restarts):
        grid = list(range(25))
        rng.shuffle(grid)
        pos_of = [0] * 25
        for idx, cid in enumerate(grid):
            pos_of[cid] = idx
        cur = eval_digrams(grid, pos_of)
        if cur > best_score:
            best_score = cur
            best_grid = list(grid)
        for step in range(steps):
            a = rng.randrange(25)
            b = rng.randrange(24)
            if b >= a:
                b += 1
            ca, cb = grid[a], grid[b]
            grid[a], grid[b] = cb, ca
            pos_of[ca], pos_of[cb] = b, a
            nxt = eval_digrams(grid, pos_of)
            if nxt >= cur or (step < steps // 2 and rng.random() < 0.08):
                cur = nxt
                if cur > best_score:
                    best_score = cur
                    best_grid = list(grid)
                    if best_score == max_possible:
                        break
            else:
                grid[a], grid[b] = ca, cb
                pos_of[ca], pos_of[cb] = a, b
        if best_score == max_possible:
            break

    grid25_str = "".join(base_alpha[c] for c in best_grid)
    pt = playfair_decrypt(mid, grid25_str, offset)
    cribs = sum(1 for pos, ch in CRIB_CHARS.items() if pt[pos] == ch)
    ioc = index_of_coincidence(pt)
    return {
        "digram_matches": best_score,
        "digram_max": max_possible,
        "cribs": cribs,
        "ioc": ioc,
        "grid25": grid25_str,
        "pt": pt,
    }


def run_part_a(layers: list[tuple[str, str, list[int]]]) -> dict:
    """Run Part A: 25-letter invariant filter + Playfair/2Sq/4Sq/5x5 Bifid checks."""
    reduced_layers: list[tuple[str, str, list[int], set[str]]] = []
    j_missing_count = 0

    for label, mid, mid_ids in layers:
        present = set(mid)
        if len(present) <= 25:
            missing = set(STD_ALPHABET) - present
            reduced_layers.append((label, mid, mid_ids, missing))
            if "J" in missing:
                j_missing_count += 1

    bifid5_scheds = precompute_bifid5_crib_schedules()

    pf_survivors: list[tuple[str, int, str]] = []
    pf_sa_results: list[dict] = []
    ts_survivors: list[tuple[str, int, str]] = []
    fs_survivors: list[tuple[str, int, str]] = []
    bifid5_exact_tested = 0
    bifid5_exact_survivors: list[tuple[str, int, str]] = []
    bifid5_reasons: dict[str, int] = {}

    # Fixed-grid decryption tracking
    fixed_tested = 0
    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None

    base_inner_alphas = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST", STD_ALPHABET)),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA", STD_ALPHABET)),
    ]

    for label, mid, mid_ids, missing in reduced_layers:
        miss_str = "".join(sorted(missing))
        omit_ch = "J" if "J" in missing else sorted(missing)[0]
        poly = check_polygraphic_25(mid, missing)
        for off in poly["playfair_ok_offsets"]:
            pf_survivors.append((label, off, miss_str))
            sa_res = sa_playfair_on_survivor(mid, off, omit_ch)
            sa_res["outer"] = label
            sa_res["offset"] = off
            sa_res["missing"] = miss_str
            pf_sa_results.append(sa_res)
        for off in poly["twosquare_ok_offsets"]:
            ts_survivors.append((label, off, miss_str))
        for off in poly["foursquare_ok_offsets"]:
            fs_survivors.append((label, off, miss_str))

        missing_ids = {CHAR_TO_ID[c] for c in missing}
        for p in range(2, N_LEN + 1):
            ok, reason = check_bifid5_exact(mid_ids, missing_ids, bifid5_scheds[p])
            bifid5_exact_tested += 1
            bifid5_reasons[reason] = bifid5_reasons.get(reason, 0) + 1
            if ok:
                bifid5_exact_survivors.append((label, p, miss_str))

        # Fixed-grid 5x5 Playfair & Bifid decryption (omit one missing letter, prefer J if missing)
        for gname, alpha26 in base_inner_alphas:
            grid25 = alpha26.replace(omit_ch, "")
            # Playfair offsets 0, 1
            for off in (0, 1):
                pt = playfair_decrypt(mid, grid25, off)
                cribs = sum(1 for pos, ch in CRIB_CHARS.items() if pt[pos] == ch)
                fixed_tested += 1
                if cribs >= best_crib:
                    ioc = index_of_coincidence(pt)
                    if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                        best_crib = cribs
                        best_ioc = ioc
                        best_rec = {
                            "cipher": f"Playfair(off={off})",
                            "outer": label,
                            "inner": f"{gname}(-{omit_ch})",
                            "cribs": cribs,
                            "ioc": ioc,
                            "pt": pt,
                        }
            # 5x5 Bifid key periods
            for p in KEY_PERIODS:
                pt = bifid5_decrypt(mid, grid25, p)
                cribs = sum(1 for pos, ch in CRIB_CHARS.items() if pt[pos] == ch)
                fixed_tested += 1
                if cribs >= best_crib:
                    ioc = index_of_coincidence(pt)
                    if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                        best_crib = cribs
                        best_ioc = ioc
                        best_rec = {
                            "cipher": f"Bifid5(p={p})",
                            "outer": label,
                            "inner": f"{gname}(-{omit_ch})",
                            "cribs": cribs,
                            "ioc": ioc,
                            "pt": pt,
                        }

    return {
        "reduced_count": len(reduced_layers),
        "j_missing_count": j_missing_count,
        "playfair_survivors": pf_survivors,
        "playfair_sa_results": pf_sa_results,
        "twosquare_survivors": ts_survivors,
        "foursquare_survivors": fs_survivors,
        "bifid5_exact_tested": bifid5_exact_tested,
        "bifid5_exact_survivors": bifid5_exact_survivors,
        "bifid5_reasons": bifid5_reasons,
        "fixed_tested": fixed_tested,
        "fixed_crib_best": best_crib,
        "fixed_ioc_best": best_ioc,
        "fixed_best_rec": best_rec,
    }


# =============================================================================
# PART B: Outer Polyalphabetic -> Inner 27-Char Trifid (p = 3..97)
# =============================================================================
def precompute_trifid_crib_schedules() -> dict[int, list[tuple[int, int, int, int, int, int, int]]]:
    """Precompute crib-only (target*3, c0, d0, c1, d1, c2, d2) for Trifid p = 3..97."""
    schedules: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {}
    for p in range(3, N_LEN + 1):
        entries: list[tuple[int, int, int, int, int, int, int]] = []
        for pos, target_ch in CRIB_ITEMS:
            start = (pos // p) * p
            m = min(p, N_LEN - start)
            i = pos - start
            t0 = i
            t1 = m + i
            t2 = 2 * m + i
            entries.append(
                (
                    target_ch * 3,
                    start + (t0 // 3),
                    t0 % 3,
                    start + (t1 // 3),
                    t1 % 3,
                    start + (t2 // 3),
                    t2 % 3,
                )
            )
        schedules[p] = entries
    return schedules


def check_trifid_exact(
    mid_ids: list[int],
    sched: list[tuple[int, int, int, int, int, int, int]],
) -> tuple[bool, str]:
    """Exact Union-Find 3-trit coordinate constraint check over ALL 27! cubes."""
    parent = list(range(81))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tb, c0, d0, c1, d1, c2, d2 in sched:
        # L
        ra, rb = find(mid_ids[c0] * 3 + d0), find(tb)
        if ra != rb:
            parent[ra] = rb
        # R
        ra, rb = find(mid_ids[c1] * 3 + d1), find(tb + 1)
        if ra != rb:
            parent[ra] = rb
        # C
        ra, rb = find(mid_ids[c2] * 3 + d2), find(tb + 2)
        if ra != rb:
            parent[ra] = rb

    # 1. Cube bijection check (exact H08 check)
    seen_triple: set[tuple[int, int, int]] = set()
    lr_cnt: dict[tuple[int, int], int] = {}
    lc_cnt: dict[tuple[int, int], int] = {}
    rc_cnt: dict[tuple[int, int], int] = {}
    l_cnt: dict[int, int] = {}
    r_cnt: dict[int, int] = {}
    c_cnt: dict[int, int] = {}

    for ch in range(27):
        base = ch * 3
        rl = find(base)
        rr = find(base + 1)
        rc = find(base + 2)
        tri = (rl, rr, rc)
        if tri in seen_triple:
            return False, "bijection_collision"
        seen_triple.add(tri)

        # 2. Pair capacity (at most 3 cells share any 2 coordinates in 3x3x3)
        p_lr = (rl, rr)
        n_lr = lr_cnt.get(p_lr, 0) + 1
        if n_lr > 3:
            return False, "pair_cap>3"
        lr_cnt[p_lr] = n_lr

        p_lc = (rl, rc)
        n_lc = lc_cnt.get(p_lc, 0) + 1
        if n_lc > 3:
            return False, "pair_cap>3"
        lc_cnt[p_lc] = n_lc

        p_rc = (rr, rc)
        n_rc = rc_cnt.get(p_rc, 0) + 1
        if n_rc > 3:
            return False, "pair_cap>3"
        rc_cnt[p_rc] = n_rc

        # 3. Single-dimension capacity (at most 9 cells share any 1 coordinate in 3x3x3)
        nl = l_cnt.get(rl, 0) + 1
        if nl > 9:
            return False, "dim_cap>9"
        l_cnt[rl] = nl

        nr = r_cnt.get(rr, 0) + 1
        if nr > 9:
            return False, "dim_cap>9"
        r_cnt[rr] = nr

        nc = c_cnt.get(rc, 0) + 1
        if nc > 9:
            return False, "dim_cap>9"
        c_cnt[rc] = nc

    return True, "ok"


def trifid_encrypt(plaintext: str, cube: str, period: int) -> str:
    inv = {ch: idx for idx, ch in enumerate(cube)}
    out: list[str] = []
    n = len(plaintext)
    for start in range(0, n, period):
        block = plaintext[start : start + period]
        m = len(block)
        layers = [inv[ch] // 9 for ch in block]
        rows = [(inv[ch] // 3) % 3 for ch in block]
        cols = [inv[ch] % 3 for ch in block]
        seq = layers + rows + cols
        for k in range(m):
            out.append(cube[seq[3 * k] * 9 + seq[3 * k + 1] * 3 + seq[3 * k + 2]])
    return "".join(out)


def trifid_decrypt_fast(
    mid_ids: list[int],
    cube_ids: list[int],
    coord: list[int],
    u0_src: list[tuple[int, int]],
    u1_src: list[tuple[int, int]],
    u2_src: list[tuple[int, int]],
) -> list[int]:
    return [
        cube_ids[
            coord[mid_ids[u0_src[i][0]] * 3 + u0_src[i][1]] * 9
            + coord[mid_ids[u1_src[i][0]] * 3 + u1_src[i][1]] * 3
            + coord[mid_ids[u2_src[i][0]] * 3 + u2_src[i][1]]
        ]
        for i in range(N_LEN)
    ]


def build_trifid_pos_schedule(period: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    u0: list[tuple[int, int]] = []
    u1: list[tuple[int, int]] = []
    u2: list[tuple[int, int]] = []
    for start in range(0, N_LEN, period):
        m = min(period, N_LEN - start)
        for i in range(m):
            t0, t1, t2 = i, m + i, 2 * m + i
            u0.append((start + t0 // 3, t0 % 3))
            u1.append((start + t1 // 3, t1 % 3))
            u2.append((start + t2 // 3, t2 % 3))
    return u0, u1, u2


def run_part_b(layers: list[tuple[str, str, list[int]]]) -> dict:
    """Run Part B: Exact Trifid 27! constraint solver + fixed-cube decryption sweep."""
    scheds = precompute_trifid_crib_schedules()
    exact_tested = 0
    exact_survivors: list[tuple[str, int]] = []
    reasons: dict[str, int] = {}

    for label, _, mid_ids in layers:
        for p in range(3, N_LEN + 1):
            ok, reason = check_trifid_exact(mid_ids, scheds[p])
            exact_tested += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            if ok:
                exact_survivors.append((label, p))

    # Fixed-cube decryption sweep across key periods
    cubes = [
        ("STD+#", STD_ALPHABET + EXTRA_CHAR),
        ("KRYPTOS+#", KRYPTOS_ALPHABET + EXTRA_CHAR),
        ("PALIMPSEST+#", make_keyed_alphabet("PALIMPSEST", STD_ALPHABET) + EXTRA_CHAR),
        ("ABSCISSA+#", make_keyed_alphabet("ABSCISSA", STD_ALPHABET) + EXTRA_CHAR),
    ]
    alpha27_to_id = {ch: i for i, ch in enumerate(ALPHA27)}
    cube_tables = []
    for cname, cstr in cubes:
        c_ids = [alpha27_to_id[ch] for ch in cstr]
        coord = [0] * 81
        for pos, cid in enumerate(c_ids):
            coord[cid * 3] = pos // 9
            coord[cid * 3 + 1] = (pos // 3) % 3
            coord[cid * 3 + 2] = pos % 3
        cube_tables.append((cname, c_ids, coord))

    pos_scheds = {p: build_trifid_pos_schedule(p) for p in KEY_PERIODS}
    fixed_tested = 0
    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None

    for label, _, mid_ids in layers:
        for p in KEY_PERIODS:
            u0, u1, u2 = pos_scheds[p]
            # Precompute crib-only positions first? Fast enough to check full 97 only if cribs >= best
            for cname, c_ids, coord in cube_tables:
                cribs = 0
                for pos, target_ch in CRIB_ITEMS:
                    s0 = u0[pos]
                    s1 = u1[pos]
                    s2 = u2[pos]
                    pt_ch = c_ids[
                        coord[mid_ids[s0[0]] * 3 + s0[1]] * 9
                        + coord[mid_ids[s1[0]] * 3 + s1[1]] * 3
                        + coord[mid_ids[s2[0]] * 3 + s2[1]]
                    ]
                    if pt_ch == target_ch:
                        cribs += 1
                fixed_tested += 1
                if cribs >= best_crib:
                    pt_ids = trifid_decrypt_fast(mid_ids, c_ids, coord, u0, u1, u2)
                    pt_str = "".join(ALPHA27[c] for c in pt_ids)
                    alpha_only = "".join(c for c in pt_str if c != EXTRA_CHAR)
                    ioc = index_of_coincidence(alpha_only) if len(alpha_only) >= 2 else 0.0
                    if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                        best_crib = cribs
                        best_ioc = ioc
                        best_rec = {
                            "outer": label,
                            "cube": cname,
                            "period": p,
                            "cribs": cribs,
                            "ioc": ioc,
                            "pt": pt_str,
                        }

    return {
        "exact_tested": exact_tested,
        "exact_survivors": exact_survivors,
        "exact_reasons": reasons,
        "fixed_tested": fixed_tested,
        "fixed_crib_best": best_crib,
        "fixed_ioc_best": best_ioc,
        "fixed_best_rec": best_rec,
    }


# =============================================================================
# PART C: Outer Polyalphabetic -> Inner 2x13 / 13x2 Rectangular Bifid (p = 2..97)
# =============================================================================
def rect_bifid_crib_schedule(period: int, mode: str, shift: int) -> list[tuple[int, int, int]]:
    """Return crib-only list of (p_id, row_src_idx, col_src_idx)."""
    entries: list[tuple[int, int, int]] = []
    for pos, p_id in CRIB_ITEMS:
        start = (pos // period) * period
        m = min(period, N_LEN - start)
        i = pos - start
        if mode == "shift_col":
            s = shift % m
            entries.append((p_id, start + i, start + ((i - s) % m)))
        elif mode == "shift_row":
            s = shift % m
            entries.append((p_id, start + ((i - s) % m), start + i))
        elif mode == "rev_col":
            entries.append((p_id, start + i, start + (m - 1 - i)))
        elif mode == "rev_row":
            entries.append((p_id, start + (m - 1 - i), start + i))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return entries


def check_rect_bifid_exact_2x13_fast(
    mid_ids: list[int],
    sched: list[tuple[int, int, int]],
) -> tuple[bool, str]:
    """Fail-fast exact Union-Find constraint check for ANY 26! 2x13 grid."""
    # Step 1: Column capacity (max 2 per class) - fails fast on >95% of cases!
    pc = list(range(26))
    for p_id, _, c_idx in sched:
        a = p_id
        b = mid_ids[c_idx]
        while pc[a] != a:
            pc[a] = pc[pc[a]]
            a = pc[a]
        while pc[b] != b:
            pc[b] = pc[pc[b]]
            b = pc[b]
        if a != b:
            pc[a] = b

    col_sizes: dict[int, int] = {}
    col_roots = [0] * 26
    for ch in range(26):
        r = ch
        while pc[r] != r:
            pc[r] = pc[pc[r]]
            r = pc[r]
        col_roots[ch] = r
        ns = col_sizes.get(r, 0) + 1
        if ns > 2:
            return False, "col_size>2"
        col_sizes[r] = ns

    # Step 2: Row capacity (max 13) & 13+13 subset-sum partitionability
    pr = list(range(26))
    for p_id, r_idx, _ in sched:
        a = p_id
        b = mid_ids[r_idx]
        while pr[a] != a:
            pr[a] = pr[pr[a]]
            a = pr[a]
        while pr[b] != b:
            pr[b] = pr[pr[b]]
            b = pr[b]
        if a != b:
            pr[a] = b

    row_sizes: dict[int, int] = {}
    row_roots = [0] * 26
    for ch in range(26):
        r = ch
        while pr[r] != r:
            pr[r] = pr[pr[r]]
            r = pr[r]
        row_roots[ch] = r
        ns = row_sizes.get(r, 0) + 1
        if ns > 13:
            return False, "row_size>13"
        row_sizes[r] = ns

    mask = 1
    for sz in row_sizes.values():
        mask |= mask << sz
    if not (mask & (1 << 13)):
        return False, "row_no_13_partition"

    # Step 3: Bijection
    seen: set[tuple[int, int]] = set()
    for ch in range(26):
        pair = (row_roots[ch], col_roots[ch])
        if pair in seen:
            return False, "bijection_collision"
        seen.add(pair)

    return True, "ok"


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


def rect_bifid_decrypt_full(
    mid_ids: list[int],
    grid_ids: list[int],
    row_of: list[int],
    col_of: list[int],
    period: int,
    mode: str,
    shift: int,
) -> str:
    out: list[int] = []
    for start in range(0, N_LEN, period):
        m = min(period, N_LEN - start)
        if mode == "shift_col":
            s = shift % m
            for i in range(m):
                out.append(grid_ids[row_of[mid_ids[start + i]] * 13 + col_of[mid_ids[start + ((i - s) % m)]]])
        elif mode == "shift_row":
            s = shift % m
            for i in range(m):
                out.append(grid_ids[row_of[mid_ids[start + ((i - s) % m)]] * 13 + col_of[mid_ids[start + i]]])
        elif mode == "rev_col":
            for i in range(m):
                out.append(grid_ids[row_of[mid_ids[start + i]] * 13 + col_of[mid_ids[start + (m - 1 - i)]]])
        elif mode == "rev_row":
            for i in range(m):
                out.append(grid_ids[row_of[mid_ids[start + (m - 1 - i)]] * 13 + col_of[mid_ids[start + i]]])
    return "".join(STD_ALPHABET[c] for c in out)


def run_part_c(layers: list[tuple[str, str, list[int]]]) -> dict:
    """Run Part C: Exact 2x13/13x2 Bifid constraint solver + fixed-grid sweep."""
    # Precompute crib schedules for all p=2..97 x standard modes
    all_scheds: list[tuple[int, str, int, list[tuple[int, int, int]]]] = []
    for p in range(2, N_LEN + 1):
        modes: list[tuple[str, int]] = [
            ("shift_col", 1),
            ("shift_row", 1),
            ("rev_col", 0),
            ("rev_row", 0),
        ]
        if p > 2:
            modes.append(("shift_col", p - 1))
            modes.append(("shift_row", p - 1))
        for mode, s in modes:
            all_scheds.append((p, mode, s, rect_bifid_crib_schedule(p, mode, s)))

    exact_tested = 0
    exact_survivors: list[tuple[str, int, str, int]] = []
    reasons: dict[str, int] = {}

    for label, _, mid_ids in layers:
        for p, mode, s, sched in all_scheds:
            ok, reason = check_rect_bifid_exact_2x13_fast(mid_ids, sched)
            exact_tested += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            if ok:
                exact_survivors.append((label, p, mode, s))

    # Fixed-grid decryption sweep over key periods
    grids = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST", STD_ALPHABET)),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA", STD_ALPHABET)),
    ]
    grid_tables = []
    for gname, gstr in grids:
        g_ids = [CHAR_TO_ID[c] for c in gstr]
        r_of = [0] * 26
        c_of = [0] * 26
        for idx, cid in enumerate(g_ids):
            r_of[cid] = idx // 13
            c_of[cid] = idx % 13
        grid_tables.append((gname, g_ids, r_of, c_of))

    key_scheds = [
        (p, mode, s, rect_bifid_crib_schedule(p, mode, s))
        for p in KEY_PERIODS
        for mode, s in (("shift_col", 1), ("shift_row", 1), ("rev_col", 0), ("rev_row", 0))
    ]

    fixed_tested = 0
    best_crib = -1
    best_ioc = -1.0
    best_rec: dict | None = None

    for label, _, mid_ids in layers:
        for p, mode, s, sched in key_scheds:
            for gname, g_ids, r_of, c_of in grid_tables:
                cribs = 0
                for p_id, r_idx, c_idx in sched:
                    if g_ids[r_of[mid_ids[r_idx]] * 13 + c_of[mid_ids[c_idx]]] == p_id:
                        cribs += 1
                fixed_tested += 1
                if cribs >= best_crib:
                    pt_str = rect_bifid_decrypt_full(mid_ids, g_ids, r_of, c_of, p, mode, s)
                    ioc = index_of_coincidence(pt_str)
                    if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                        best_crib = cribs
                        best_ioc = ioc
                        best_rec = {
                            "outer": label,
                            "grid": gname,
                            "period": p,
                            "mode": mode,
                            "shift": s,
                            "cribs": cribs,
                            "ioc": ioc,
                            "pt": pt_str,
                        }

    return {
        "exact_tested": exact_tested,
        "exact_survivors": exact_survivors,
        "exact_reasons": reasons,
        "fixed_tested": fixed_tested,
        "fixed_crib_best": best_crib,
        "fixed_ioc_best": best_ioc,
        "fixed_best_rec": best_rec,
    }


# =============================================================================
# Self-Verification on Synthetic Genuine 2-Stage Ciphertexts
# =============================================================================
def verify_implementation() -> None:
    """Verify zero false rejections on synthetic genuine 2-stage ciphertexts with K4 cribs."""
    rng = random.Random(2026)

    # Synthetic 97-char plaintext with exact K4 cribs (avoiding J for 25-letter tests)
    alpha25 = STD_ALPHABET.replace("J", "")
    pt_list = [alpha25[rng.randrange(25)] for _ in range(N_LEN)]
    for pos, ch in CRIB_CHARS.items():
        pt_list[pos] = ch
    # Ensure no doubled PT digrams for Playfair test (offset=0)
    for s in range(0, N_LEN - 1, 2):
        if pt_list[s] == pt_list[s + 1]:
            if s not in CRIB_CHARS:
                pt_list[s] = "X" if pt_list[s] != "X" else "Q"
            elif (s + 1) not in CRIB_CHARS:
                pt_list[s + 1] = "X" if pt_list[s + 1] != "X" else "Q"
    synth_pt = "".join(pt_list)

    # 1. Synthetic Inner Playfair + Outer Vigenere("PALIMPSEST")
    grid25 = KRYPTOS_ALPHABET.replace("J", "")
    pf_mid = playfair_encrypt(synth_pt, grid25, offset=0)
    assert playfair_decrypt(pf_mid, grid25, offset=0) == synth_pt
    pf_ct = vigenere_encrypt(pf_mid, "PALIMPSEST", KRYPTOS_ALPHABET)
    peeled_pf = vigenere_decrypt(pf_ct, "PALIMPSEST", KRYPTOS_ALPHABET)
    assert peeled_pf == pf_mid
    assert len(set(peeled_pf)) <= 25
    poly_res = check_polygraphic_25(peeled_pf, set(STD_ALPHABET) - set(peeled_pf))
    assert 0 in poly_res["playfair_ok_offsets"], "False rejection on genuine 2-stage Playfair"

    # 2. Synthetic Inner 5x5 Bifid (p=7) + Outer Vigenere("ABSCISSA")
    b5_mid = bifid5_encrypt(synth_pt, grid25, 7)
    assert bifid5_decrypt(b5_mid, grid25, 7) == synth_pt
    b5_ct = vigenere_encrypt(b5_mid, "ABSCISSA", STD_ALPHABET)
    peeled_b5 = vigenere_decrypt(b5_ct, "ABSCISSA", STD_ALPHABET)
    assert peeled_b5 == b5_mid
    b5_scheds = precompute_bifid5_crib_schedules()
    ok_b5, _ = check_bifid5_exact(
        [CHAR_TO_ID[c] for c in peeled_b5],
        {CHAR_TO_ID[c] for c in (set(STD_ALPHABET) - set(peeled_b5))},
        b5_scheds[7],
    )
    assert ok_b5, "False rejection on genuine 2-stage 5x5 Bifid"

    # 3. Synthetic Inner 27-char Trifid (p=11) + Outer Vigenere("KRYPTOS")
    # Note: make sure synthetic Trifid output has no '#' so outer 26-letter Vig can encrypt it
    cube27 = KRYPTOS_ALPHABET + EXTRA_CHAR
    trifid_scheds = precompute_trifid_crib_schedules()
    for attempt in range(50):
        pt26 = [STD_ALPHABET[rng.randrange(26)] for _ in range(N_LEN)]
        for pos, ch in CRIB_CHARS.items():
            pt26[pos] = ch
        t_mid = trifid_encrypt("".join(pt26), cube27, 11)
        if EXTRA_CHAR not in t_mid:
            t_ct = vigenere_encrypt(t_mid, "KRYPTOS", STD_ALPHABET)
            peeled_t = vigenere_decrypt(t_ct, "KRYPTOS", STD_ALPHABET)
            ok_t, reason_t = check_trifid_exact([CHAR_TO_ID[c] for c in peeled_t], trifid_scheds[11])
            assert ok_t, f"False rejection on genuine 2-stage Trifid: {reason_t}"
            break

    # 4. Synthetic Inner 2x13 Rect Bifid (p=13, shift_col, s=1) + Outer Vigenere("SANBORN")
    r_mid = rect_bifid_encrypt(synth_pt, KRYPTOS_ALPHABET, 13, "shift_col", 1)
    r_ct = vigenere_encrypt(r_mid, "SANBORN", KRYPTOS_ALPHABET)
    peeled_r = vigenere_decrypt(r_ct, "SANBORN", KRYPTOS_ALPHABET)
    ok_r, reason_r = check_rect_bifid_exact_2x13_fast(
        [CHAR_TO_ID[c] for c in peeled_r],
        rect_bifid_crib_schedule(13, "shift_col", 1),
    )
    assert ok_r, f"False rejection on genuine 2-stage 2x13 Bifid: {reason_r}"


def main() -> None:
    t0 = time.perf_counter()
    verify_implementation()
    t_ver = time.perf_counter()

    print("=" * 78)
    print("Experiment H24: Two-Stage Hybrid (Fractionation / Polygraphic x Polyalphabetic)")
    print("=" * 78)
    print(f"[OK] Synthetic 2-stage self-verification passed ({t_ver - t0:.3f}s)")

    layers, raw_outer = build_outer_layers(K4_CIPHERTEXT)
    print(
        f"Outer layers: {len(KEYWORDS)} keywords x 2 alphabets x 3 modes + Caesar(52) + Atbash(2) "
        f"= {raw_outer} raw ({len(layers)} unique intermediate strings)\n"
    )

    # Part A
    ta0 = time.perf_counter()
    res_a = run_part_a(layers)
    ta1 = time.perf_counter()
    print(f"--- Part A: Outer Polyalphabetic -> Inner 25-Letter Ciphers ({ta1 - ta0:.2f}s) ---")
    print(
        f"Outer layers reducing unique alphabet to <= 25: "
        f"{res_a['reduced_count']} / {len(layers)} "
        f"(of which 'J' missing: {res_a['j_missing_count']})"
    )
    print(f"  Playfair exact invariant survivors  : {len(res_a['playfair_survivors'])}")
    if res_a["playfair_sa_results"]:
        best_pf_sa = max(
            res_a["playfair_sa_results"],
            key=lambda r: (r["cribs"], r["ioc"]),
        )
        full_pf = [r for r in res_a["playfair_sa_results"] if r["cribs"] == 24]
        j_pf = [r for r in res_a["playfair_sa_results"] if "J" in r["missing"]]
        print(
            f"    Playfair SA on all {len(res_a['playfair_sa_results'])} survivors: "
            f"24/24={len(full_pf)}, J-missing={len(j_pf)}, "
            f"best={best_pf_sa['cribs']}/24 (digrams={best_pf_sa['digram_matches']}/{best_pf_sa['digram_max']}, "
            f"IoC={best_pf_sa['ioc']:.4f}, {best_pf_sa['outer']} off={best_pf_sa['offset']} miss={best_pf_sa['missing']})"
        )
    print(f"  Two-Square exact invariant survivors: {len(res_a['twosquare_survivors'])}")
    if res_a["twosquare_survivors"]:
        print(f"    Samples: {res_a['twosquare_survivors'][:5]}")
    print(f"  Four-Square exact invariant survivors: {len(res_a['foursquare_survivors'])}")
    if res_a["foursquare_survivors"]:
        print(f"    Samples: {res_a['foursquare_survivors'][:5]}")
    print(
        f"  5x5 Bifid exact 25! solver (p=2..97): {len(res_a['bifid5_exact_survivors'])} / "
        f"{res_a['bifid5_exact_tested']} consistent | reasons={res_a['bifid5_reasons']}"
    )
    if res_a["bifid5_exact_survivors"]:
        print(f"    Samples: {res_a['bifid5_exact_survivors'][:5]}")
    if res_a["fixed_best_rec"]:
        r = res_a["fixed_best_rec"]
        print(
            f"  Fixed 5x5 sweep ({res_a['fixed_tested']} configs): "
            f"crib_best={r['cribs']}/24 | IoC={r['ioc']:.4f} | "
            f"{r['outer']} -> {r['cipher']} [{r['inner']}]"
        )
    print()

    # Part B
    tb0 = time.perf_counter()
    res_b = run_part_b(layers)
    tb1 = time.perf_counter()
    print(f"--- Part B: Outer Polyalphabetic -> Inner 27-Char Trifid ({tb1 - tb0:.2f}s) ---")
    print(
        f"  Exact 27! solver (p=3..97): {len(res_b['exact_survivors'])} / "
        f"{res_b['exact_tested']} consistent | reasons={res_b['exact_reasons']}"
    )
    if res_b["exact_survivors"]:
        print(f"    Samples: {res_b['exact_survivors'][:10]}")
    if res_b["fixed_best_rec"]:
        r = res_b["fixed_best_rec"]
        print(
            f"  Fixed-cube sweep ({res_b['fixed_tested']} configs): "
            f"crib_best={r['cribs']}/24 | IoC={r['ioc']:.4f} | "
            f"{r['outer']} -> Trifid(p={r['period']}, {r['cube']})"
        )
    print()

    # Part C
    tc0 = time.perf_counter()
    res_c = run_part_c(layers)
    tc1 = time.perf_counter()
    print(f"--- Part C: Outer Polyalphabetic -> Inner 2x13 / 13x2 Bifid ({tc1 - tc0:.2f}s) ---")
    print(
        f"  Exact 26! solver (p=2..97): {len(res_c['exact_survivors'])} / "
        f"{res_c['exact_tested']} consistent | reasons={res_c['exact_reasons']}"
    )
    if res_c["exact_survivors"]:
        print(f"    Samples: {res_c['exact_survivors'][:10]}")
    if res_c["fixed_best_rec"]:
        r = res_c["fixed_best_rec"]
        print(
            f"  Fixed-grid sweep ({res_c['fixed_tested']} configs): "
            f"crib_best={r['cribs']}/24 | IoC={r['ioc']:.4f} | "
            f"{r['outer']} -> RectBifid(p={r['period']}, {r['mode']}, s={r['shift']}, {r['grid']})"
        )
    print()

    # Overall Summary
    all_fixed = [
        ("Part A (5x5)", res_a["fixed_best_rec"]),
        ("Part B (Trifid)", res_b["fixed_best_rec"]),
        ("Part C (2x13 Bifid)", res_c["fixed_best_rec"]),
    ]
    valid_fixed = [(tag, r) for tag, r in all_fixed if r is not None]
    best_tag, best_overall = max(valid_fixed, key=lambda x: (x[1]["cribs"], x[1]["ioc"]))
    total_exact_checks = (
        res_a["reduced_count"] * 2 * 3  # Playfair, 2Sq, 4Sq x 2 offsets
        + res_a["bifid5_exact_tested"]
        + res_b["exact_tested"]
        + res_c["exact_tested"]
    )
    total_fixed_checks = res_a["fixed_tested"] + res_b["fixed_tested"] + res_c["fixed_tested"]

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Unique outer layers tested        : {len(layers)} (from {raw_outer} raw configs)")
    print(f"Outer layers with <= 25 unique ch : {res_a['reduced_count']} (J missing: {res_a['j_missing_count']})")
    print(f"Total exact constraint checks     : {total_exact_checks:,}")
    print(f"Total fixed-grid decryption checks: {total_fixed_checks:,}")
    print(f"Grand total checks                : {total_exact_checks + total_fixed_checks:,}")
    print(
        f"Overall fixed crib_best           : {best_overall['cribs']}/24 "
        f"(IoC={best_overall['ioc']:.4f}, {best_tag})"
    )
    print(f"Total runtime                     : {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
