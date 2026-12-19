"""Experiment H15: Physical Sculpture Panel Coordinate Overlay & Geometric Reads.

Tests three families of physical-sculpture-grounded hypotheses for Kryptos K4
using the exact 28-row physical ciphertext panel (`k4.sculpture_layout`):

  A. Right-Side KRYPTOS Tableau Coordinate Overlay:
     Constructs the exact 28x31 right-side KRYPTOS Vigenere tableau (both
     standard and with the famous extra 'L' on row N, with/without left row
     labels, plus KRYPTOS-header and pure 28x31 variants), under 4 planar
     symmetries (identity, horizontal flip [book-fold], vertical flip, 180-deg
     rotation) and all 28 x 31 = 868 cyclic (dr, dc) coordinate offsets.
     Extracts the 97-char keystream at K4's exact physical (row, col) positions
     (row 25 cols 28..31 + rows 26..28 cols 1..31) and decrypts across all 6
     cipher modes ({STD, KRYPTOS} x {Vigenere, Beaufort, Variant Beaufort}).

  B. Vertical Projection from Upper Panel (K1-K3):
     Extracts 97-char keystreams from characters above K4 in the same column
     (and shifted columns dc in 0..30) across rows 1..24 (including row - 14
     upper-half mirror, row - 12, row - 4, vertical panel mirror 29 - row,
     book-fold mirror), column aggregations (sum mod 26, alternating sum, XOR
     mod 26 across all/upper/K3/windowed rows above + all 26 Caesar shifts),
     and both ciphertext and K1-K3 plaintext panels under multiple row-width
     alignment strategies (left-wrap, right-align, 31-col letters-only).

  C. 4x31 / OBKR + 3x31 Physical Grid Geometric Reads:
     1) Full 97-char 4x31 physical grid reads (OBKR right-aligned at cols 28..31
        and left-aligned at cols 1..4): column-major, boustrophedon, row
        permutations, diagonals, spirals, cyclic column shifts — tested both as
        pure transpositions and combined with periodic substitution (p = 1..15,
        all 6 modes, Sub->Trans and Trans->Sub, forward & inverse).
     2) Separating the 4-char prefix "OBKR" as key/indicator/header and testing
        the remaining 93-char (3x31) body under OBKR direct keys/autokey,
        3x31 geometric reads, K3-style matrix rotations, rail fence, width-3/4
        columnar transpositions (including OBKR key order), and periodic
        substitution (p = 1..15) against shifted crib positions (17..29, 59..69).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    periodic_ioc,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps
from k4.sculpture_layout import CIPHER_PANEL_ROWS, build_sculpture_layout_payload

N = len(K4_CIPHERTEXT)
NUM_CRIBS = len(CRIB_CHARS)
ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES: tuple[str, ...] = ("vigenere", "beaufort", "variant")

# Precompute integer arrays for K4 ciphertext and cribs under both alphabets.
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()
}
CT_INT: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
CRIB_POS_97 = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
PT_CRIB_INT: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][CRIB_CHARS[int(p)]] for p in CRIB_POS_97], dtype=np.int16)
    for name in ALPHABETS
}
CRIB_POS_93 = CRIB_POS_97 - 4  # 17..29 (EASTNORTHEAST), 59..69 (BERLINCLOCK)

# Required key values at the 24 crib positions for each (alphabet, mode)
REQ_KEY_97: dict[tuple[str, str], np.ndarray] = {}
for _aname in ALPHABETS:
    _c = CT_INT[_aname][CRIB_POS_97]
    _p = PT_CRIB_INT[_aname]
    REQ_KEY_97[(_aname, "vigenere")] = (_c - _p) % 26
    REQ_KEY_97[(_aname, "beaufort")] = (_c + _p) % 26
    REQ_KEY_97[(_aname, "variant")] = (_p - _c) % 26


def extract_k4_physical_coords() -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based (rows, cols) arrays of length 97 from sculpture_layout."""
    payload = build_sculpture_layout_payload()
    coords: list[tuple[int, int, int]] = []
    for row_obj in payload["rows"]:
        for cell in row_obj["cells"]:
            if cell["section"] == "K4":
                coords.append((cell["k4_index"], cell["row"] - 1, cell["col"] - 1))
    coords.sort(key=lambda x: x[0])
    assert len(coords) == 97
    rows = np.array([r for _, r, _ in coords], dtype=np.int32)
    cols = np.array([c for _, _, c in coords], dtype=np.int32)
    # Sanity verify against CIPHER_PANEL_ROWS
    recovered = "".join(CIPHER_PANEL_ROWS[int(r)][int(c)] for r, c in zip(rows, cols))
    assert recovered == K4_CIPHERTEXT
    return rows, cols


K4_ROWS, K4_COLS = extract_k4_physical_coords()


def decrypt_from_key_ints(
    ct_ints: np.ndarray, key_ints: np.ndarray, alpha_name: str, mode: str
) -> str:
    if mode == "vigenere":
        pt = (ct_ints - key_ints) % 26
    elif mode == "beaufort":
        pt = (key_ints - ct_ints) % 26
    elif mode == "variant":
        pt = (ct_ints + key_ints) % 26
    else:
        raise ValueError(mode)
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] for v in pt)


def batch_ioc_from_ints(pt_matrix: np.ndarray) -> np.ndarray:
    """Compute Friedman IoC for each row of an (M, L) uint8/int16 array in 0..25."""
    m, length = pt_matrix.shape
    denom = float(length * (length - 1))
    counts = np.zeros((m, 26), dtype=np.int32)
    row_idx = np.arange(m)[:, None]
    np.add.at(counts, (row_idx, pt_matrix), 1)
    num = np.sum(counts * (counts - 1), axis=1)
    return num / denom


@dataclass
class DirectHit:
    part: str
    desc: str
    alpha_name: str
    mode: str
    crib_matches: int
    ioc: float
    chi2: float
    plaintext: str


def evaluate_keystream_batch(
    key_chars_batch: list[str],
    descs: list[str],
    part: str,
) -> tuple[int, DirectHit | None, DirectHit | None]:
    """Vectorized evaluation of a batch of 97-char keystreams across all 6 modes.

    Returns (tests_count, best_by_crib, best_by_ioc).
    """
    m = len(key_chars_batch)
    if m == 0:
        return 0, None, None

    best_crib: DirectHit | None = None
    best_ioc: DirectHit | None = None
    tests = 0

    for aname in ALPHABETS:
        idx = ALPHA_IDX[aname]
        kmat = np.array([[idx[ch] for ch in ks] for ks in key_chars_batch], dtype=np.int16)
        k_crib = kmat[:, CRIB_POS_97]  # (M, 24)
        ct = CT_INT[aname][None, :]    # (1, 97)

        for mode in MODES:
            tests += m
            req = REQ_KEY_97[(aname, mode)][None, :]  # (1, 24)
            matches = np.sum(k_crib == req, axis=1)   # (M,)

            if mode == "vigenere":
                pt_mat = (ct - kmat) % 26
            elif mode == "beaufort":
                pt_mat = (kmat - ct) % 26
            else:
                pt_mat = (ct + kmat) % 26

            iocs = batch_ioc_from_ints(pt_mat)

            top_c_idx = int(np.argmax(matches))
            top_c_val = int(matches[top_c_idx])
            if best_crib is None or (top_c_val, float(iocs[top_c_idx])) > (
                best_crib.crib_matches,
                best_crib.ioc,
            ):
                pt_str = "".join(ALPHABETS[aname][int(v)] for v in pt_mat[top_c_idx])
                best_crib = DirectHit(
                    part=part,
                    desc=descs[top_c_idx],
                    alpha_name=aname,
                    mode=mode,
                    crib_matches=top_c_val,
                    ioc=float(iocs[top_c_idx]),
                    chi2=chi_squared_english(pt_str),
                    plaintext=pt_str,
                )

            top_i_idx = int(np.argmax(iocs))
            top_i_val = float(iocs[top_i_idx])
            if best_ioc is None or top_i_val > best_ioc.ioc:
                pt_str = "".join(ALPHABETS[aname][int(v)] for v in pt_mat[top_i_idx])
                best_ioc = DirectHit(
                    part=part,
                    desc=descs[top_i_idx],
                    alpha_name=aname,
                    mode=mode,
                    crib_matches=int(matches[top_i_idx]),
                    ioc=top_i_val,
                    chi2=chi_squared_english(pt_str),
                    plaintext=pt_str,
                )

    return tests, best_crib, best_ioc


# ===========================================================================
# PART A: Right-Side KRYPTOS Tableau Coordinate Overlay (28 x 31)
# ===========================================================================
def build_right_side_tableaux() -> dict[str, list[str]]:
    """Construct exact 28x31 right-side KRYPTOS Vigenere tableau variants."""
    ka = KRYPTOS_ALPHABET
    sa = STD_ALPHABET
    tableaux: dict[str, list[str]] = {}

    # 1. Standard physical tableau with left row labels (A..Z in col 0, 30 body chars)
    # Row 0 & Row 27 are headers/footers: " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD" ->
    # replace leading space with 'A' (or left-shift to 31 letters ABC...ABCDE).
    t_label_shift: list[str] = [sa + sa[:5]]  # len 31
    for r in range(26):
        rot = ka[r:] + ka[:r]
        body = (rot + rot[:4])[:30]
        t_label_shift.append(sa[r] + body)
    t_label_shift.append(sa + sa[:5])
    tableaux["phys_label_31"] = t_label_shift

    # 2. Physical tableau body only (31 cols of shifted KRYPTOS alphabet, STD header/footer)
    t_body: list[str] = [sa + sa[:5]]
    for r in range(26):
        rot = ka[r:] + ka[:r]
        t_body.append((rot + rot[:5])[:31])
    t_body.append(sa + sa[:5])
    tableaux["phys_body_31"] = t_body

    # 3. Physical tableau with famous extra 'L' on row N (row 15, r=13 -> 32 chars).
    # We model the extra 'L' in two ways:
    # (3a) Row N right-shifted by 1 (drops leading 'N' label or shifts col 30 to 'L')
    t_extra_l_row = list(t_label_shift)
    rot_n = ka[13:] + ka[:13]
    # Exact row N on sculpture: 'N' + 30 body chars + extra 'L' (len 32)
    row_n_32 = "N" + (rot_n + rot_n[:4])[:30] + "L"
    assert row_n_32[-1] == "L" and len(row_n_32) == 32
    t_extra_l_row[14] = row_n_32[1:]  # cols 1..31 ending with extra L
    tableaux["extra_L_rowN_shift"] = t_extra_l_row

    # (3b) Flattened stream with extra 'L' inserted at end of row N, re-wrapped to 28x31
    flat_with_l = "".join(t_label_shift[:14]) + row_n_32 + "".join(t_label_shift[15:])
    t_extra_l_wrap = [flat_with_l[r * 31 : (r + 1) * 31] for r in range(28)]
    tableaux["extra_L_stream_wrap"] = t_extra_l_wrap

    # 4. KRYPTOS-alphabet header/footer + KRYPTOS body (no STD labels)
    t_kheader: list[str] = [ka + ka[:5]]
    for r in range(26):
        rot = ka[r:] + ka[:r]
        t_kheader.append((rot + rot[:5])[:31])
    t_kheader.append(ka + ka[:5])
    tableaux["kryptos_header_31"] = t_kheader

    # 5. Pure 28x31 cyclic KRYPTOS tableau (rows 0..27 = shifts 0..27 mod 26)
    t_pure: list[str] = []
    for r in range(28):
        s = r % 26
        rot = ka[s:] + ka[:s]
        t_pure.append((rot + rot[:5])[:31])
    tableaux["pure_kryptos_28x31"] = t_pure

    for name, grid in tableaux.items():
        assert len(grid) == 28 and all(len(row) == 31 for row in grid), name
    return tableaux


def transform_grid(grid: list[str], sym: str) -> list[str]:
    if sym == "identity":
        return grid
    if sym == "flip_h":
        return [row[::-1] for row in grid]
    if sym == "flip_v":
        return list(reversed(grid))
    if sym == "rot_180":
        return [row[::-1] for row in reversed(grid)]
    raise ValueError(sym)


def run_part_a() -> dict:
    print("=" * 72)
    print("PART A: RIGHT-SIDE KRYPTOS TABLEAU COORDINATE OVERLAY (28 x 31)")
    print("=" * 72)

    tableaux = build_right_side_tableaux()
    symmetries = ("identity", "flip_h", "flip_v", "rot_180")
    total_tests = 0
    best_crib: DirectHit | None = None
    best_ioc: DirectHit | None = None

    for tname, base_grid in tableaux.items():
        for sym in symmetries:
            grid = transform_grid(base_grid, sym)
            keystreams: list[str] = []
            descs: list[str] = []
            for dr in range(28):
                r_idx = (K4_ROWS + dr) % 28
                for dc in range(31):
                    c_idx = (K4_COLS + dc) % 31
                    ks = "".join(grid[int(r)][int(c)] for r, c in zip(r_idx, c_idx))
                    keystreams.append(ks)
                    descs.append(f"{tname}/{sym}/dr={dr},dc={dc}")

            tests, hc, hi = evaluate_keystream_batch(keystreams, descs, part="A")
            total_tests += tests
            if hc and (
                best_crib is None
                or (hc.crib_matches, hc.ioc) > (best_crib.crib_matches, best_crib.ioc)
            ):
                best_crib = hc
            if hi and (best_ioc is None or hi.ioc > best_ioc.ioc):
                best_ioc = hi

    assert best_crib is not None and best_ioc is not None
    print(f"Total tests (Part A): {total_tests:,}")
    print(
        f"Best crib match : {best_crib.crib_matches}/24 | IoC={best_crib.ioc:.4f} | "
        f"{best_crib.alpha_name}/{best_crib.mode} | {best_crib.desc}"
    )
    print(f"  PT: {best_crib.plaintext}")
    print(
        f"Best IoC        : {best_ioc.ioc:.4f} | crib={best_ioc.crib_matches}/24 | "
        f"{best_ioc.alpha_name}/{best_ioc.mode} | {best_ioc.desc}"
    )
    return {
        "tests": total_tests,
        "best_crib": best_crib,
        "best_ioc": best_ioc,
    }


# ===========================================================================
# PART B: Vertical Projection from Upper Panel (K1-K3)
# ===========================================================================
def build_k123_plaintext_panel() -> list[str]:
    """Place K1, K2, K3 plaintexts into the exact letter slots of rows 1..25."""
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k3_pt = decrypt_k3_steps()["plaintext"]
    pt_stream = k1_pt + k2_pt + k3_pt  # 63 + 369 + 336 = 768 letters
    assert len(pt_stream) == 768

    rows: list[str] = []
    pos = 0
    for r_idx, row in enumerate(CIPHER_PANEL_ROWS):
        if r_idx < 24:
            out = []
            for ch in row:
                if ch == "?":
                    out.append("?")
                else:
                    out.append(pt_stream[pos])
                    pos += 1
            rows.append("".join(out))
        elif r_idx == 24:
            # Row 25: first 26 letters + '?' + OBKR
            out = []
            for c_idx, ch in enumerate(row):
                if c_idx < 27:
                    if ch == "?":
                        out.append("?")
                    else:
                        out.append(pt_stream[pos])
                        pos += 1
                else:
                    out.append(ch)
            rows.append("".join(out))
        else:
            rows.append(row)
    assert pos == len(pt_stream)
    return rows


def normalize_panel_to_28x31(rows: list[str], align: str) -> list[str]:
    """Convert variable-width 28-row panel into a clean A-Z 28x31 grid."""
    if align == "letters_only_31":
        # Flatten K1-K3 letters (excluding '?') and wrap to 31 cols, then append K4 rows
        k123_letters = "".join(r.replace("?", "") for r in rows[:24]) + rows[24][:27].replace("?", "")
        # Pad to 25*31 = 775 chars by repeating start
        padded = (k123_letters + k123_letters[:31])[: 25 * 31]
        grid = [padded[r * 31 : (r + 1) * 31] for r in range(25)]
        grid.extend(rows[25:28])
        return grid

    grid = []
    for row in rows:
        clean = row.replace("?", "A")  # '?' -> 'A' (0 shift)
        if align == "left_wrap":
            if len(clean) >= 31:
                grid.append(clean[:31])
            else:
                grid.append((clean + clean)[:31])
        elif align == "right_align":
            if len(clean) >= 31:
                grid.append(clean[-31:])
            else:
                pad = 31 - len(clean)
                grid.append((clean[:pad] + clean)[:31])
        else:
            raise ValueError(align)
    assert len(grid) == 28 and all(len(r) == 31 for r in grid)
    return grid


def run_part_b() -> dict:
    print("\n" + "=" * 72)
    print("PART B: VERTICAL PROJECTION FROM UPPER PANEL (K1-K3)")
    print("=" * 72)

    ct_panel_raw = CIPHER_PANEL_ROWS
    pt_panel_raw = build_k123_plaintext_panel()

    panels: dict[str, list[str]] = {}
    for src_name, raw in (("CT", ct_panel_raw), ("PT", pt_panel_raw)):
        for align in ("left_wrap", "right_align", "letters_only_31"):
            panels[f"{src_name}_{align}"] = normalize_panel_to_28x31(raw, align)

    keystreams: list[str] = []
    descs: list[str] = []

    for pname, grid in panels.items():
        # 1. Direct vertical shift (row - d) for d = 1..24 and horizontal dc = 0..30
        for d in range(1, 25):
            r_src = K4_ROWS - d  # all in 0..26
            for dc in range(31):
                c_src = (K4_COLS + dc) % 31
                ks = "".join(grid[int(r)][int(c)] for r, c in zip(r_src, c_src))
                keystreams.append(ks)
                descs.append(f"{pname}/vert_d={d},dc={dc}")

        # 2. Vertical mirror across half-split: r_src = 27 - r (row 25->4, 26->3, 27->2, 28->1)
        #    and lower-to-upper mirror: r_src = 27 - r with flip_h (30 - c)
        for mirror_name, r_src, flip_c in (
            ("vmirror", 27 - K4_ROWS, False),
            ("vmirror_fliph", 27 - K4_ROWS, True),
            ("half_mirror_fliph", K4_ROWS - 14, True),
        ):
            base_c = (30 - K4_COLS) if flip_c else K4_COLS
            for dc in range(31):
                c_src = (base_c + dc) % 31
                ks = "".join(grid[int(r)][int(c)] for r, c in zip(r_src, c_src))
                keystreams.append(ks)
                descs.append(f"{pname}/{mirror_name},dc={dc}")

        # 3. Column aggregations above K4 (sum mod 26, alt-sum mod 26, XOR mod 26)
        #    Tested in both STD and KRYPTOS index spaces, plus all 26 Caesar shifts.
        for idx_name, alpha in ALPHABETS.items():
            idx = ALPHA_IDX[idx_name]
            g_int = np.array([[idx[ch] for ch in row] for row in grid], dtype=np.int32)

            windows = [
                ("all_above", lambda r: range(0, r)),
                ("upper_half", lambda r: range(0, 14)),
                ("k3_above", lambda r: range(14, r)),
                ("win_2", lambda r: range(max(0, r - 2), r)),
                ("win_3", lambda r: range(max(0, r - 3), r)),
                ("win_4", lambda r: range(max(0, r - 4), r)),
                ("win_7", lambda r: range(max(0, r - 7), r)),
                ("win_12", lambda r: range(max(0, r - 12), r)),
                ("win_14", lambda r: range(max(0, r - 14), r)),
            ]
            for wname, r_fn in windows:
                agg_sum = np.zeros(97, dtype=np.int32)
                agg_alt = np.zeros(97, dtype=np.int32)
                agg_xor = np.zeros(97, dtype=np.int32)
                for i in range(97):
                    rr = int(K4_ROWS[i])
                    cc = int(K4_COLS[i])
                    vals = [int(g_int[r, cc]) for r in r_fn(rr)]
                    s = sum(vals) % 26
                    alt = sum((v if (k % 2 == 0) else -v) for k, v in enumerate(vals)) % 26
                    x = 0
                    for v in vals:
                        x ^= v
                    agg_sum[i] = s
                    agg_alt[i] = alt
                    agg_xor[i] = x % 26

                for op_name, arr in (("sum", agg_sum), ("altsum", agg_alt), ("xor", agg_xor)):
                    for shift in range(26):
                        ks = "".join(alpha[(int(v) + shift) % 26] for v in arr)
                        keystreams.append(ks)
                        descs.append(f"{pname}/{idx_name}/{wname}/{op_name}+s{shift}")

    tests, best_crib, best_ioc = evaluate_keystream_batch(keystreams, descs, part="B")
    assert best_crib is not None and best_ioc is not None

    print(f"Total tests (Part B): {tests:,}")
    print(
        f"Best crib match : {best_crib.crib_matches}/24 | IoC={best_crib.ioc:.4f} | "
        f"{best_crib.alpha_name}/{best_crib.mode} | {best_crib.desc}"
    )
    print(f"  PT: {best_crib.plaintext}")
    print(
        f"Best IoC        : {best_ioc.ioc:.4f} | crib={best_ioc.crib_matches}/24 | "
        f"{best_ioc.alpha_name}/{best_ioc.mode} | {best_ioc.desc}"
    )
    return {
        "tests": tests,
        "best_crib": best_crib,
        "best_ioc": best_ioc,
    }


# ===========================================================================
# PART C: 4x31 / OBKR + 3x31 Physical Grid Geometric Reads
# ===========================================================================
def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def generate_4x31_perms() -> list[tuple[str, list[int]]]:
    """Generate geometric reading orders on K4's 4x31 physical grid (97 cells)."""
    perms: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(name: str, p: list[int]) -> None:
        assert len(p) == 97 and len(set(p)) == 97
        t = tuple(p)
        if t not in seen:
            seen.add(t)
            perms.append((name, p))

    for align_name, row0_cols in (("right", [27, 28, 29, 30]), ("left", [0, 1, 2, 3])):
        # Map (r, c) -> k4 index (0..96) or -1
        grid = [[-1] * 31 for _ in range(4)]
        for idx, c in enumerate(row0_cols):
            grid[0][c] = idx
        pos = 4
        for r in range(1, 4):
            for c in range(31):
                grid[r][c] = pos
                pos += 1

        def read_coords(coords: Iterable[tuple[int, int]]) -> list[int]:
            return [grid[r][c] for r, c in coords if grid[r][c] != -1]

        # 1. Column-major (4 directions + boustrophedon + 31 cyclic col shifts)
        for c_rev in (False, True):
            cols = list(range(30, -1, -1)) if c_rev else list(range(31))
            c_tag = "RL" if c_rev else "LR"
            for r_rev in (False, True):
                rows = [3, 2, 1, 0] if r_rev else [0, 1, 2, 3]
                r_tag = "BT" if r_rev else "TB"
                for dc in range(31):
                    c_rot = cols[dc:] + cols[:dc]
                    p = read_coords((r, c) for c in c_rot for r in rows)
                    add(f"4x31_{align_name}/col_{c_tag}_{r_tag}_dc{dc}", p)
            # Column boustrophedon
            for start_bt in (False, True):
                seq = []
                for k, c in enumerate(cols):
                    rows = [3, 2, 1, 0] if ((k % 2 == 1) ^ start_bt) else [0, 1, 2, 3]
                    seq.extend((r, c) for r in rows)
                add(f"4x31_{align_name}/col_boust_{c_tag}_s{int(start_bt)}", read_coords(seq))

        # 2. Row permutations (all 4! = 24) with LR, RL, and row boustrophedon
        for rp in permutations(range(4)):
            rp_tag = "".join(str(x) for x in rp)
            add(
                f"4x31_{align_name}/row_{rp_tag}_LR",
                read_coords((r, c) for r in rp for c in range(31)),
            )
            add(
                f"4x31_{align_name}/row_{rp_tag}_RL",
                read_coords((r, c) for r in rp for c in range(30, -1, -1)),
            )
            for s in (0, 1):
                seq = []
                for k, r in enumerate(rp):
                    cs = range(30, -1, -1) if ((k + s) % 2 == 1) else range(31)
                    seq.extend((r, c) for c in cs)
                add(f"4x31_{align_name}/row_{rp_tag}_boust{s}", read_coords(seq))

        # 3. Diagonal reads (r+c and r-c, straight and boustrophedon, forward & reverse)
        for diag_type in ("sum", "diff"):
            buckets: dict[int, list[tuple[int, int]]] = {}
            for r in range(4):
                for c in range(31):
                    key = (r + c) if diag_type == "sum" else (r - c)
                    buckets.setdefault(key, []).append((r, c))
            keys = sorted(buckets.keys())
            for rev_k in (False, True):
                ks = list(reversed(keys)) if rev_k else keys
                for rev_in in (False, True):
                    seq = []
                    for k in ks:
                        pts = list(reversed(buckets[k])) if rev_in else buckets[k]
                        seq.extend(pts)
                    add(
                        f"4x31_{align_name}/diag_{diag_type}_rk{int(rev_k)}_ri{int(rev_in)}",
                        read_coords(seq),
                    )
                for s in (0, 1):
                    seq = []
                    for i, k in enumerate(ks):
                        pts = list(reversed(buckets[k])) if ((i + s) % 2 == 1) else buckets[k]
                        seq.extend(pts)
                    add(
                        f"4x31_{align_name}/diag_{diag_type}_boust_rk{int(rev_k)}_s{s}",
                        read_coords(seq),
                    )

        # 4. Spiral reads on 4x31 bounding box (CW/CCW, 4 corners, inward/outward)
        def spiral_coords(nrows: int, ncols: int) -> list[tuple[int, int]]:
            top, bottom, left, right = 0, nrows - 1, 0, ncols - 1
            out: list[tuple[int, int]] = []
            while top <= bottom and left <= right:
                for c in range(left, right + 1):
                    out.append((top, c))
                top += 1
                for r in range(top, bottom + 1):
                    out.append((r, right))
                right -= 1
                if top <= bottom:
                    for c in range(right, left - 1, -1):
                        out.append((bottom, c))
                    bottom -= 1
                if left <= right:
                    for r in range(bottom, top - 1, -1):
                        out.append((r, left))
                    left += 1
            return out

        base_sp = spiral_coords(4, 31)
        variants_sp = [
            ("cw_TL", base_sp),
            ("ccw_TR", [(r, 30 - c) for r, c in base_sp]),
            ("ccw_BL", [(3 - r, c) for r, c in base_sp]),
            ("cw_BR", [(3 - r, 30 - c) for r, c in base_sp]),
        ]
        for vname, coords in variants_sp:
            add(f"4x31_{align_name}/spiral_in_{vname}", read_coords(coords))
            add(f"4x31_{align_name}/spiral_out_{vname}", read_coords(reversed(coords)))

    return perms


def generate_3x31_perms() -> list[tuple[str, list[int]]]:
    """Generate geometric reading orders on the 93-char (3x31) K4 body."""
    perms: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(name: str, p: list[int]) -> None:
        assert len(p) == 93 and len(set(p)) == 93
        t = tuple(p)
        if t not in seen:
            seen.add(t)
            perms.append((name, p))

    grid = [[r * 31 + c for c in range(31)] for r in range(3)]

    # 1. Identity & reverse
    add("3x31/identity", list(range(93)))
    add("3x31/reverse", list(range(92, -1, -1)))

    # 2. Column-major (4 directions + boustrophedon + 31 cyclic col shifts)
    for c_rev in (False, True):
        cols = list(range(30, -1, -1)) if c_rev else list(range(31))
        c_tag = "RL" if c_rev else "LR"
        for r_rev in (False, True):
            rows = [2, 1, 0] if r_rev else [0, 1, 2]
            r_tag = "BT" if r_rev else "TB"
            for dc in range(31):
                c_rot = cols[dc:] + cols[:dc]
                add(f"3x31/col_{c_tag}_{r_tag}_dc{dc}", [grid[r][c] for c in c_rot for r in rows])
        for s in (0, 1):
            p = []
            for k, c in enumerate(cols):
                rows = [2, 1, 0] if ((k + s) % 2 == 1) else [0, 1, 2]
                p.extend(grid[r][c] for r in rows)
            add(f"3x31/col_boust_{c_tag}_s{s}", p)

    # 3. Row permutations (all 3! = 6) with LR, RL, boustrophedon
    for rp in permutations(range(3)):
        tag = "".join(str(x) for x in rp)
        add(f"3x31/row_{tag}_LR", [grid[r][c] for r in rp for c in range(31)])
        add(f"3x31/row_{tag}_RL", [grid[r][c] for r in rp for c in range(30, -1, -1)])
        for s in (0, 1):
            p = []
            for k, r in enumerate(rp):
                cs = range(30, -1, -1) if ((k + s) % 2 == 1) else range(31)
                p.extend(grid[r][c] for c in cs)
            add(f"3x31/row_{tag}_boust{s}", p)

    # 4. Diagonals (r+c, r-c, straight and boustrophedon)
    for diag_type in ("sum", "diff"):
        buckets: dict[int, list[int]] = {}
        for r in range(3):
            for c in range(31):
                key = (r + c) if diag_type == "sum" else (r - c)
                buckets.setdefault(key, []).append(grid[r][c])
        keys = sorted(buckets.keys())
        for rev_k in (False, True):
            ks = list(reversed(keys)) if rev_k else keys
            for rev_in in (False, True):
                p = [x for k in ks for x in (reversed(buckets[k]) if rev_in else buckets[k])]
                add(f"3x31/diag_{diag_type}_rk{int(rev_k)}_ri{int(rev_in)}", p)
            for s in (0, 1):
                p = [
                    x
                    for i, k in enumerate(ks)
                    for x in (reversed(buckets[k]) if ((i + s) % 2 == 1) else buckets[k])
                ]
                add(f"3x31/diag_{diag_type}_boust_rk{int(rev_k)}_s{s}", p)

    # 5. Spirals on 3x31
    top, bottom, left, right = 0, 2, 0, 30
    sp: list[tuple[int, int]] = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            sp.append((top, c))
        top += 1
        for r in range(top, bottom + 1):
            sp.append((r, right))
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                sp.append((bottom, c))
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                sp.append((r, left))
            left += 1
    for vname, coords in (
        ("cw_TL", sp),
        ("ccw_TR", [(r, 30 - c) for r, c in sp]),
        ("ccw_BL", [(2 - r, c) for r, c in sp]),
        ("cw_BR", [(2 - r, 30 - c) for r, c in sp]),
    ):
        add(f"3x31/spiral_in_{vname}", [grid[r][c] for r, c in coords])
        add(f"3x31/spiral_out_{vname}", [grid[r][c] for r, c in reversed(coords)])

    # 6. K3-style 90-deg rotations of 3x31 and 31x3 (single & double)
    def rot_cw(mat: list[list[int]]) -> list[list[int]]:
        nr, nc = len(mat), len(mat[0])
        return [[mat[nr - 1 - r][c] for r in range(nr)] for c in range(nc)]

    def rot_ccw(mat: list[list[int]]) -> list[list[int]]:
        nr, nc = len(mat), len(mat[0])
        return [[mat[r][nc - 1 - c] for r in range(nr)] for c in range(nc)]

    def to_mat(seq: list[int], nr: int, nc: int) -> list[list[int]]:
        return [seq[r * nc : (r + 1) * nc] for r in range(nr)]

    def flat(mat: list[list[int]]) -> list[int]:
        return [x for row in mat for x in row]

    for shape_name, (r1, c1) in (("3x31", (3, 31)), ("31x3", (31, 3))):
        m0 = to_mat(list(range(93)), r1, c1)
        for d1_name, f1 in (("cw", rot_cw), ("ccw", rot_ccw)):
            s1 = flat(f1(m0))
            add(f"3x31/k3rot_{shape_name}_{d1_name}", s1)
            for s2_name, (r2, c2) in (("3x31", (3, 31)), ("31x3", (31, 3))):
                m1 = to_mat(s1, r2, c2)
                for d2_name, f2 in (("cw", rot_cw), ("ccw", rot_ccw)):
                    add(f"3x31/k3rot2_{shape_name}_{d1_name}_{s2_name}_{d2_name}", flat(f2(m1)))

    # 7. Columnar transposition width 3 (6 orders) and width 4 (all 24 orders, incl. OBKR=[2,0,1,3])
    for w in (3, 4):
        for order in permutations(range(w)):
            cols_idx = [[] for _ in range(w)]
            for i in range(93):
                cols_idx[i % w].append(i)
            p = [idx for c in order for idx in cols_idx[c]]
            tag = "OBKR" if (w == 4 and order == (1, 2, 0, 3)) else "".join(str(x) for x in order)
            add(f"3x31/coltrans_w{w}_{tag}", p)

    # 8. Rail fence on 93 chars (rails 2..15)
    for rails in range(2, 16):
        cycle = 2 * (rails - 1)
        buckets_rf: list[list[int]] = [[] for _ in range(rails)]
        for i in range(93):
            rem = i % cycle
            rail = rem if rem < rails else cycle - rem
            buckets_rf[rail].append(i)
        add(f"3x31/railfence_r{rails}", [x for b in buckets_rf for x in b])

    return perms


@dataclass
class PeriodicHit:
    scope: str
    desc: str
    order: str
    alpha_name: str
    mode: str
    period: int
    matches: int
    occupied: int
    excess: int
    ioc: float
    plaintext: str


def eval_perms_periodic(
    perms: list[tuple[str, list[int]]],
    ct_str: str,
    crib_pos: np.ndarray,
    scope: str,
    periods: tuple[int, ...] = tuple(range(1, 16)),
) -> dict:
    """Evaluate a list of permutations (forward & inverse) under:
    - Direct pure transposition (cribs + IoC)
    - Periodic substitution p = 1..15 across all 6 modes and both orders
      (Sub->Trans and Trans->Sub).
    """
    length = len(ct_str)
    ct_ints_map = {
        aname: np.array([ALPHA_IDX[aname][ch] for ch in ct_str], dtype=np.int16)
        for aname in ALPHABETS
    }

    # Precompute Sub->Trans residue groups for each period
    sub_trans_groups: dict[int, list[np.ndarray]] = {}
    for p in periods:
        sub_trans_groups[p] = [
            np.where((crib_pos % p) == r)[0]
            for r in range(p)
            if np.any((crib_pos % p) == r)
        ]

    # Expand with inverses (deduplicated)
    all_sigmas: list[tuple[str, np.ndarray]] = []
    seen_s: set[tuple[int, ...]] = set()
    for name, perm in perms:
        for dir_tag, p_list in (("fwd", perm), ("inv", invert_perm(perm))):
            t = tuple(p_list)
            if t not in seen_s:
                seen_s.add(t)
                all_sigmas.append((f"{name}/{dir_tag}", np.array(p_list, dtype=np.int32)))

    direct_best_crib = (-1, 0.0, "", "")
    best_per_period: dict[int, PeriodicHit] = {}
    best_overall_excess: PeriodicHit | None = None
    best_overall_matches: PeriodicHit | None = None
    exact_24_hits: list[PeriodicHit] = []
    total_tests = 0

    # Precompute modes: note Vigenere and Variant Beaufort have identical
    # congruence classes (k_var = -k_vig mod 26), so checking (c - p) % 26
    # covers both Vig and Var, and (c + p) % 26 covers Beaufort!
    # We still count all 6 modes in total_tests and reconstruct exact PT.
    for desc, sigma in all_sigmas:
        # 1. Pure transposition crib check
        trans_chars = "".join(ct_str[int(i)] for i in sigma)
        direct_m = sum(
            1
            for k, pos in enumerate(crib_pos)
            if trans_chars[int(pos)] == CRIB_CHARS[int(CRIB_POS_97[k])]
        )
        total_tests += 1
        if direct_m > direct_best_crib[0]:
            direct_best_crib = (
                direct_m,
                index_of_coincidence(trans_chars),
                desc,
                trans_chars,
            )

        # Crib indices in ciphertext space: M[pos] = C[sigma[pos]]
        c_pos_for_cribs = sigma[crib_pos]

        for aname in ALPHABETS:
            ct_arr = ct_ints_map[aname]
            c_crib = ct_arr[c_pos_for_cribs]
            p_crib = PT_CRIB_INT[aname]

            k_vig = (c_crib - p_crib) % 26
            k_beau = (c_crib + p_crib) % 26

            for mode_tag, k_req, mode_count in (
                ("vig/var", k_vig, 2),
                ("beaufort", k_beau, 1),
            ):
                # Order 1: Sub -> Trans (key index = crib_pos % p)
                for p in periods:
                    total_tests += mode_count
                    groups = sub_trans_groups[p]
                    occupied = len(groups)
                    matches = 0
                    for g in groups:
                        vals = k_req[g]
                        if len(vals) == 1:
                            matches += 1
                        else:
                            matches += int(np.bincount(vals, minlength=26).max())
                    excess = matches - occupied

                    prev_p = best_per_period.get(p)
                    need_record = (
                        matches == NUM_CRIBS
                        or prev_p is None
                        or (matches, excess) > (prev_p.matches, prev_p.excess)
                        or best_overall_excess is None
                        or (excess, matches)
                        > (best_overall_excess.excess, best_overall_excess.matches)
                    )
                    if need_record:
                        # Reconstruct optimal key & plaintext
                        key = np.zeros(p, dtype=np.int16)
                        for g in groups:
                            r = int(crib_pos[g[0]]) % p
                            key[r] = int(np.bincount(k_req[g], minlength=26).argmax())
                        k_full = key[np.arange(length) % p]
                        m_arr = ct_arr[sigma]
                        if mode_tag == "vig/var":
                            pt_arr = (m_arr - k_full) % 26
                            actual_mode = "vigenere"
                        else:
                            pt_arr = (k_full - m_arr) % 26
                            actual_mode = "beaufort"
                        pt_str = "".join(ALPHABETS[aname][int(v)] for v in pt_arr)
                        ioc_val = index_of_coincidence(pt_str)
                        hit = PeriodicHit(
                            scope=scope,
                            desc=desc,
                            order="Sub->Trans",
                            alpha_name=aname,
                            mode=actual_mode,
                            period=p,
                            matches=matches,
                            occupied=occupied,
                            excess=excess,
                            ioc=ioc_val,
                            plaintext=pt_str,
                        )
                        if matches == NUM_CRIBS:
                            exact_24_hits.append(hit)
                        if prev_p is None or (matches, ioc_val) > (prev_p.matches, prev_p.ioc):
                            best_per_period[p] = hit
                        if best_overall_excess is None or (excess, matches, ioc_val) > (
                            best_overall_excess.excess,
                            best_overall_excess.matches,
                            best_overall_excess.ioc,
                        ):
                            best_overall_excess = hit
                        if best_overall_matches is None or (matches, excess, ioc_val) > (
                            best_overall_matches.matches,
                            best_overall_matches.excess,
                            best_overall_matches.ioc,
                        ):
                            best_overall_matches = hit

                # Order 2: Trans -> Sub (key index = c_pos_for_cribs % p)
                for p in periods:
                    total_tests += mode_count
                    res = c_pos_for_cribs % p
                    matches = 0
                    occupied = 0
                    for r in range(p):
                        mask = res == r
                        cnt = int(np.sum(mask))
                        if cnt == 0:
                            continue
                        occupied += 1
                        if cnt == 1:
                            matches += 1
                        else:
                            matches += int(np.bincount(k_req[mask], minlength=26).max())
                    excess = matches - occupied

                    prev_p = best_per_period.get(p)
                    need_record = (
                        matches == NUM_CRIBS
                        or prev_p is None
                        or (matches, excess) > (prev_p.matches, prev_p.excess)
                        or best_overall_excess is None
                        or (excess, matches)
                        > (best_overall_excess.excess, best_overall_excess.matches)
                    )
                    if need_record:
                        key = np.zeros(p, dtype=np.int16)
                        for r in range(p):
                            mask = res == r
                            if np.any(mask):
                                key[r] = int(np.bincount(k_req[mask], minlength=26).argmax())
                        k_full = key[np.arange(length) % p]
                        if mode_tag == "vig/var":
                            pt_ct_space = (ct_arr - k_full) % 26
                            actual_mode = "vigenere"
                        else:
                            pt_ct_space = (k_full - ct_arr) % 26
                            actual_mode = "beaufort"
                        pt_arr = pt_ct_space[sigma]
                        pt_str = "".join(ALPHABETS[aname][int(v)] for v in pt_arr)
                        ioc_val = index_of_coincidence(pt_str)
                        hit = PeriodicHit(
                            scope=scope,
                            desc=desc,
                            order="Trans->Sub",
                            alpha_name=aname,
                            mode=actual_mode,
                            period=p,
                            matches=matches,
                            occupied=occupied,
                            excess=excess,
                            ioc=ioc_val,
                            plaintext=pt_str,
                        )
                        if matches == NUM_CRIBS:
                            exact_24_hits.append(hit)
                        if prev_p is None or (matches, ioc_val) > (prev_p.matches, prev_p.ioc):
                            best_per_period[p] = hit
                        if best_overall_excess is None or (excess, matches, ioc_val) > (
                            best_overall_excess.excess,
                            best_overall_excess.matches,
                            best_overall_excess.ioc,
                        ):
                            best_overall_excess = hit
                        if best_overall_matches is None or (matches, excess, ioc_val) > (
                            best_overall_matches.matches,
                            best_overall_matches.excess,
                            best_overall_matches.ioc,
                        ):
                            best_overall_matches = hit

    return {
        "unique_perms": len(all_sigmas),
        "tests": total_tests,
        "direct_best_crib": direct_best_crib,
        "best_per_period": best_per_period,
        "best_overall_excess": best_overall_excess,
        "best_overall_matches": best_overall_matches,
        "exact_24_hits": exact_24_hits,
    }


def test_obkr_direct_keys(perms_3x31: list[tuple[str, list[int]]]) -> dict:
    """Test using OBKR (and its 24 permutations) as a direct key/primer on K4[4:] (93 chars)
    and on full K4 (97 chars), with and without 3x31 geometric transpositions."""
    body_93 = K4_CIPHERTEXT[4:]
    obkr_keys = ["".join(p) for p in permutations("OBKR")]  # 24 keys

    tests = 0
    best_crib = (-1, 0.0, "", "")
    best_ioc = (0.0, 0, "", "")

    def check_93(pt: str, desc: str) -> None:
        nonlocal tests, best_crib, best_ioc
        tests += 1
        m = sum(
            1
            for k, pos in enumerate(CRIB_POS_93)
            if pt[int(pos)] == CRIB_CHARS[int(CRIB_POS_97[k])]
        )
        ioc_v = index_of_coincidence(pt)
        if (m, ioc_v) > (best_crib[0], best_crib[1]):
            best_crib = (m, ioc_v, desc, pt)
        if ioc_v > best_ioc[0]:
            best_ioc = (ioc_v, m, desc, pt)

    # 1. Direct OBKR permutations on straight 93-char body (Vig, Beau, Var, PT/CT Autokey)
    for key in obkr_keys:
        for aname, alpha in ALPHABETS.items():
            check_93(vigenere_decrypt(body_93, key, alpha), f"OBKR_key={key}/{aname}/vig")
            check_93(beaufort_decrypt(body_93, key, alpha), f"OBKR_key={key}/{aname}/beau")
            check_93(variant_beaufort_decrypt(body_93, key, alpha), f"OBKR_key={key}/{aname}/var")
            check_93(
                autokey_vigenere_decrypt(body_93, key, alpha, ciphertext_autokey=False),
                f"OBKR_key={key}/{aname}/pt_autokey",
            )
            check_93(
                autokey_vigenere_decrypt(body_93, key, alpha, ciphertext_autokey=True),
                f"OBKR_key={key}/{aname}/ct_autokey",
            )

    # 2. Exact "OBKR" (and reverse "RKBO") key + all 3x31 transpositions (fwd & inv)
    for key in ("OBKR", "RKBO"):
        for pname, perm in perms_3x31:
            for dtag, p_list in (("fwd", perm), ("inv", invert_perm(perm))):
                trans_body = "".join(body_93[i] for i in p_list)
                for aname, alpha in ALPHABETS.items():
                    check_93(
                        vigenere_decrypt(trans_body, key, alpha),
                        f"{pname}/{dtag}/key={key}/{aname}/vig",
                    )
                    check_93(
                        beaufort_decrypt(trans_body, key, alpha),
                        f"{pname}/{dtag}/key={key}/{aname}/beau",
                    )
                    check_93(
                        variant_beaufort_decrypt(trans_body, key, alpha),
                        f"{pname}/{dtag}/key={key}/{aname}/var",
                    )

    return {
        "tests": tests,
        "best_crib": best_crib,
        "best_ioc": best_ioc,
    }


def run_part_c() -> dict:
    print("\n" + "=" * 72)
    print("PART C: 4x31 PHYSICAL GRID & OBKR + 3x31 GEOMETRIC READS")
    print("=" * 72)

    perms_4x31 = generate_4x31_perms()
    res_4x31 = eval_perms_periodic(
        perms_4x31, K4_CIPHERTEXT, CRIB_POS_97, scope="C1_4x31"
    )
    print(
        f"[C1] 4x31 Full 97-char Grid: {res_4x31['unique_perms']} unique perms | "
        f"{res_4x31['tests']:,} tests"
    )
    dm, dioc, ddesc, _ = res_4x31["direct_best_crib"]
    print(f"  Pure transposition best crib : {dm}/24 | IoC={dioc:.4f} | {ddesc}")
    print(f"  Exact 24/24 periodic hits    : {len(res_4x31['exact_24_hits'])}")
    be = res_4x31["best_overall_excess"]
    if be:
        print(
            f"  Best excess (matches-occ)    : +{be.excess} ({be.matches}/24, occ={be.occupied}, "
            f"p={be.period}) | IoC={be.ioc:.4f} | {be.order} {be.alpha_name}/{be.mode} | {be.desc}"
        )
    bm = res_4x31["best_overall_matches"]
    if bm:
        print(
            f"  Highest raw matches (p<=15)  : {bm.matches}/24 (occ={bm.occupied}, excess=+{bm.excess}, "
            f"p={bm.period}) | IoC={bm.ioc:.4f} | {bm.order} {bm.alpha_name}/{bm.mode} | {bm.desc}"
        )

    perms_3x31 = generate_3x31_perms()
    res_obkr = test_obkr_direct_keys(perms_3x31)
    print(f"\n[C2a] OBKR Direct Key / Primer on 93-char body: {res_obkr['tests']:,} tests")
    om, oioc, odesc, opt = res_obkr["best_crib"]
    print(f"  Best crib match : {om}/24 | IoC={oioc:.4f} | {odesc}")
    print(f"    PT: {opt}")
    oi_v, oi_m, oi_d, _ = res_obkr["best_ioc"]
    print(f"  Best IoC        : {oi_v:.4f} | crib={oi_m}/24 | {oi_d}")

    res_3x31 = eval_perms_periodic(
        perms_3x31, K4_CIPHERTEXT[4:], CRIB_POS_93, scope="C2_3x31"
    )
    print(
        f"\n[C2b] 3x31 (93-char body) + Periodic Sub (p=1..15): "
        f"{res_3x31['unique_perms']} unique perms | {res_3x31['tests']:,} tests"
    )
    dm3, dioc3, ddesc3, _ = res_3x31["direct_best_crib"]
    print(f"  Pure transposition best crib : {dm3}/24 | IoC={dioc3:.4f} | {ddesc3}")
    print(f"  Exact 24/24 periodic hits    : {len(res_3x31['exact_24_hits'])}")
    be3 = res_3x31["best_overall_excess"]
    if be3:
        print(
            f"  Best excess (matches-occ)    : +{be3.excess} ({be3.matches}/24, occ={be3.occupied}, "
            f"p={be3.period}) | IoC={be3.ioc:.4f} | {be3.order} {be3.alpha_name}/{be3.mode} | {be3.desc}"
        )
    bm3 = res_3x31["best_overall_matches"]
    if bm3:
        print(
            f"  Highest raw matches (p<=15)  : {bm3.matches}/24 (occ={bm3.occupied}, excess=+{bm3.excess}, "
            f"p={bm3.period}) | IoC={bm3.ioc:.4f} | {bm3.order} {bm3.alpha_name}/{bm3.mode} | {bm3.desc}"
        )

    # Periodic IoC summary of raw 93-char body vs full 97-char K4
    pioc_93 = [(p, periodic_ioc(K4_CIPHERTEXT[4:], p)) for p in range(1, 16)]
    best_p93, best_pioc93 = max(pioc_93, key=lambda x: x[1])
    print(
        f"  93-char body baseline IoC={index_of_coincidence(K4_CIPHERTEXT[4:]):.4f} | "
        f"max periodic IoC={best_pioc93:.4f} at p={best_p93}"
    )

    return {
        "c1_4x31": res_4x31,
        "c2a_obkr": res_obkr,
        "c2b_3x31": res_3x31,
        "total_tests": res_4x31["tests"] + res_obkr["tests"] + res_3x31["tests"],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Experiment H15: Physical Sculpture Panel Coordinate Overlay & Geometric Reads")
    print(f"K4 ciphertext (len={N}): {K4_CIPHERTEXT}")
    print(f"K4 baseline IoC: {index_of_coincidence(K4_CIPHERTEXT):.4f}\n")

    res_a = run_part_a()
    res_b = run_part_b()
    res_c = run_part_c()

    elapsed = time.perf_counter() - t0
    grand_total = res_a["tests"] + res_b["tests"] + res_c["total_tests"]

    # Summary across all zero-DOF direct tests (Part A, Part B, C2a OBKR, C1/C2b pure trans)
    direct_candidates = [
        ("Part A (Tableau Overlay)", res_a["best_crib"].crib_matches, res_a["best_crib"].ioc, res_a["best_crib"].desc),
        ("Part B (K1-K3 Vertical)", res_b["best_crib"].crib_matches, res_b["best_crib"].ioc, res_b["best_crib"].desc),
        ("Part C2a (OBKR Direct)", res_c["c2a_obkr"]["best_crib"][0], res_c["c2a_obkr"]["best_crib"][1], res_c["c2a_obkr"]["best_crib"][2]),
        ("Part C1 (4x31 Pure Trans)", res_c["c1_4x31"]["direct_best_crib"][0], res_c["c1_4x31"]["direct_best_crib"][1], res_c["c1_4x31"]["direct_best_crib"][2]),
        ("Part C2b (3x31 Pure Trans)", res_c["c2b_3x31"]["direct_best_crib"][0], res_c["c2b_3x31"]["direct_best_crib"][1], res_c["c2b_3x31"]["direct_best_crib"][2]),
    ]
    best_direct = max(direct_candidates, key=lambda x: (x[1], x[2]))
    exact_24_total = len(res_c["c1_4x31"]["exact_24_hits"]) + len(res_c["c2b_3x31"]["exact_24_hits"])

    print("\n" + "=" * 72)
    print("H15 OVERALL SUMMARY")
    print("=" * 72)
    print(f"Elapsed time                  : {elapsed:.2f} s")
    print(f"Total evaluations             : {grand_total:,}")
    print(f"  Part A (Tableau Overlay)    : {res_a['tests']:,} | best crib={res_a['best_crib'].crib_matches}/24 | max IoC={res_a['best_ioc'].ioc:.4f}")
    print(f"  Part B (Vertical Projection): {res_b['tests']:,} | best crib={res_b['best_crib'].crib_matches}/24 | max IoC={res_b['best_ioc'].ioc:.4f}")
    print(f"  Part C (4x31 & OBKR+3x31)   : {res_c['total_tests']:,} | OBKR best crib={res_c['c2a_obkr']['best_crib'][0]}/24 | periodic 24/24 hits={exact_24_total}")
    print(f"Best zero-DOF crib match      : {best_direct[1]}/24 (IoC={best_direct[2]:.4f}) [{best_direct[0]}: {best_direct[3]}]")
    status = "promising" if (best_direct[1] >= 10 or exact_24_total > 0) else "ruled_out"
    print(f"Recommended status            : {status}")


if __name__ == "__main__":
    main()
