"""Experiment H52: Non-Standard Trifid Variants (ALL 27! Cubes) & Transposed-Key Vigenere/Quagmire.

Part A: Non-Standard 27-Char Trifid Variants across ALL 27! Cubes (Exact Union-Find Proof)
  - Extends H08 (which only tested standard Delastelle horizontal LRC Trifid) to:
    * All 6 trit-plane orders: LRC, LCR, RLC, RCL, CLR, CRL
    * Read modes:
      1. normal
      2. reversed-group-trits   (each output 3-trit group reversed)
      3. reversed-group-order   (output groups emitted in reverse order)
      4. reversed-trit-stream   (entire 3m-trit stream reversed)
      5. interleaved-by-2       (evens then odds: S[0::2] + S[1::2])
      6. column-major           (inverse/reverse Trifid: write 3m horizontally, read 3xm rows)
      7. shifted-trit-stream    (cyclic shift s = 1..2p-1, plus full 1..3p-1 check)
    * Periods p = 3..97
  - Uses exact Union-Find coordinate closure over the 81 ternary coordinate variables
    (27 symbols x 3 coordinates) to prove mathematical impossibility across ALL 27! cubes
    via three exact Pigeonhole invariants:
      (1) Cell collision: >= 2 distinct symbols share (find(L), find(R), find(C))
      (2) Line overflow:  >= 4 distinct symbols share any 2-coordinate class pair
      (3) Plane overflow: >= 10 distinct symbols share any 1-coordinate class
  - Also runs a fixed-cube sweep on surviving non-shifted configurations for concrete
    crib_best / IoC diagnostics.

Part B: Transposed-Key Vigenere / Quagmire
  - Tests whether a known Kryptos/Berlin/Carter text or repeating keyword
    (PALIMPSEST, ABSCISSA, KRYPTOS, BERLINCLOCK, EASTNORTHEAST, MENGENLEHREUHR,
    WELTZEITUHR, K1/K2/K3 PT & CT, etc.) was transposed via:
      * Columnar transposition w = 2..7 (all 5,912 permutations, both forward & inverse)
      * K3-style 90/180/270-degree single and double matrix rotations
    and then used as the 97-character keystream across all 6 modes:
      (STD / KRYPTOS) x (Vigenere / Beaufort / Variant Beaufort).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)
from k4.k123 import (
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)

# =============================================================================
# Shared Constants
# =============================================================================

N_LEN = len(K4_CIPHERTEXT)  # 97
EXTRA_CHAR = "#"
ALPHA27 = STD_ALPHABET + EXTRA_CHAR
CHAR27_TO_ID = {ch: i for i, ch in enumerate(ALPHA27)}
CT_IDS27 = [CHAR27_TO_ID[ch] for ch in K4_CIPHERTEXT]

CRIB_ITEMS = sorted((pos, CHAR27_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
CRIB_POSITIONS = [pos for pos, _ in CRIB_ITEMS]
CRIB_TARGET_IDS = [tid for _, tid in CRIB_ITEMS]
TOTAL_CRIBS = len(CRIB_ITEMS)  # 24

PLANE_ORDERS: list[tuple[str, tuple[int, int, int]]] = [
    ("LRC", (0, 1, 2)),
    ("LCR", (0, 2, 1)),
    ("RLC", (1, 0, 2)),
    ("RCL", (1, 2, 0)),
    ("CLR", (2, 0, 1)),
    ("CRL", (2, 1, 0)),
]

BASE_READ_MODES = [
    "normal",
    "reversed-group-trits",
    "reversed-group-order",
    "reversed-trit-stream",
    "interleaved-by-2",
    "column-major",
]


# =============================================================================
# Part A: Non-Standard Trifid Variants & Exact Union-Find Closure
# =============================================================================


def _map_stream_index(mode: str, t: int, m: int, shift: int = 0) -> int:
    """Map encryption trit-stream index t in [0, 3m) to output-trit index r in [0, 3m).

    Output-trit index r corresponds to ciphertext symbol C_{r // 3}, coordinate (r % 3).
    """
    m3 = 3 * m
    if mode == "normal":
        return t
    if mode == "reversed-group-trits":
        return 3 * (t // 3) + (2 - (t % 3))
    if mode == "reversed-group-order":
        return 3 * (m - 1 - (t // 3)) + (t % 3)
    if mode == "reversed-trit-stream":
        return m3 - 1 - t
    if mode == "interleaved-by-2":
        if (t & 1) == 0:
            return t >> 1
        return ((m3 + 1) >> 1) + (t >> 1)
    if mode == "shifted-trit-stream":
        return (t - shift) % m3
    if mode == "column-major":
        # Written horizontally as S[3*i + d], read as 3 rows of length m:
        # C_k gets (S[k], S[m+k], S[2m+k]), so t = q*m + k -> r = 3*k + q.
        return 3 * (t % m) + (t // m)
    raise ValueError(f"Unknown read mode: {mode}")


def trifid_variant_encrypt(
    plaintext: str,
    cube: str,
    period: int,
    plane_order: tuple[int, int, int],
    mode: str,
    shift: int = 0,
) -> str:
    """Reference encryptor for any non-standard Trifid variant."""
    inv = {ch: idx for idx, ch in enumerate(cube)}
    p0, p1, p2 = plane_order
    out: list[str] = []
    n = len(plaintext)

    for start in range(0, n, period):
        block = plaintext[start : start + period]
        m = len(block)
        m3 = 3 * m
        coords = [(inv[ch] // 9, (inv[ch] // 3) % 3, inv[ch] % 3) for ch in block]

        if mode == "column-major":
            stream = [0] * m3
            for i, c in enumerate(coords):
                stream[3 * i] = c[p0]
                stream[3 * i + 1] = c[p1]
                stream[3 * i + 2] = c[p2]
        else:
            stream = (
                [c[p0] for c in coords]
                + [c[p1] for c in coords]
                + [c[p2] for c in coords]
            )

        out_trits = [0] * m3
        for t in range(m3):
            r = _map_stream_index(mode, t, m, shift)
            out_trits[r] = stream[t]

        for k in range(m):
            c_idx = out_trits[3 * k] * 9 + out_trits[3 * k + 1] * 3 + out_trits[3 * k + 2]
            out.append(cube[c_idx])
    return "".join(out)


def trifid_variant_decrypt(
    ciphertext: str,
    cube: str,
    period: int,
    plane_order: tuple[int, int, int],
    mode: str,
    shift: int = 0,
) -> str:
    """Reference decryptor for any non-standard Trifid variant."""
    inv = {ch: idx for idx, ch in enumerate(cube)}
    p0, p1, p2 = plane_order
    out: list[str] = []
    n = len(ciphertext)

    for start in range(0, n, period):
        block = ciphertext[start : start + period]
        m = len(block)
        m3 = 3 * m
        out_trits: list[int] = []
        for ch in block:
            idx = inv[ch]
            out_trits.append(idx // 9)
            out_trits.append((idx // 3) % 3)
            out_trits.append(idx % 3)

        stream = [0] * m3
        for t in range(m3):
            r = _map_stream_index(mode, t, m, shift)
            stream[t] = out_trits[r]

        for i in range(m):
            c = [0, 0, 0]
            if mode == "column-major":
                c[p0] = stream[3 * i]
                c[p1] = stream[3 * i + 1]
                c[p2] = stream[3 * i + 2]
            else:
                c[p0] = stream[i]
                c[p1] = stream[m + i]
                c[p2] = stream[2 * m + i]
            out.append(cube[c[0] * 9 + c[1] * 3 + c[2]])
    return "".join(out)


def union_find_check_variant(
    ct_ids: list[int],
    crib_items: list[tuple[int, int]],
    period: int,
    plane_order: tuple[int, int, int],
    mode: str,
    shift: int = 0,
    n_len: int = N_LEN,
) -> tuple[str, int]:
    """Exact Union-Find constraint closure across ALL 27! cubes.

    Returns (status, num_equiv_classes), where status is one of:
      - "cell_collision"  : >= 2 symbols forced into the same 3D cell (exact contradiction)
      - "line_overflow"   : >= 4 symbols forced onto the same 2D line (exact contradiction)
      - "plane_overflow"  : >= 10 symbols forced onto the same 1D plane (exact contradiction)
      - "consistent"      : no Pigeonhole contradiction from Union-Find closure alone
    """
    parent = list(range(81))
    p0, p1, p2 = plane_order
    is_col_major = mode == "column-major"

    for pos, target_ch in crib_items:
        blk = pos // period
        start = blk * period
        m = period if start + period <= n_len else n_len - start
        i = pos - start
        if is_col_major:
            t0 = 3 * i
            t1 = t0 + 1
            t2 = t0 + 2
        else:
            t0 = i
            t1 = m + i
            t2 = 2 * m + i

        r0 = _map_stream_index(mode, t0, m, shift)
        r1 = _map_stream_index(mode, t1, m, shift)
        r2 = _map_stream_index(mode, t2, m, shift)

        u0 = ct_ids[start + (r0 // 3)] * 3 + (r0 % 3)
        u1 = ct_ids[start + (r1 // 3)] * 3 + (r1 % 3)
        u2 = ct_ids[start + (r2 // 3)] * 3 + (r2 % 3)

        base = target_ch * 3
        # Union (u0, base+p0), (u1, base+p1), (u2, base+p2)
        for a, b in ((u0, base + p0), (u1, base + p1), (u2, base + p2)):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                parent[a] = b

    # Compress all 81 roots
    roots = [0] * 81
    for x in range(81):
        r = x
        while parent[r] != r:
            r = parent[r]
        roots[x] = r

    num_classes = len(set(roots))

    # 1. Exact cell collision check: two distinct symbols with identical (r0, r1, r2)
    seen_cells: set[tuple[int, int, int]] = set()
    for ch in range(27):
        b = ch * 3
        sig = (roots[b], roots[b + 1], roots[b + 2])
        if sig in seen_cells:
            return "cell_collision", num_classes
        seen_cells.add(sig)

    # 2. Exact line capacity check: >3 symbols sharing any 2-coordinate class pair
    c01: dict[tuple[int, int], int] = {}
    c02: dict[tuple[int, int], int] = {}
    c12: dict[tuple[int, int], int] = {}
    for ch in range(27):
        b = ch * 3
        r0, r1, r2 = roots[b], roots[b + 1], roots[b + 2]
        k01 = (r0, r1)
        v = c01.get(k01, 0) + 1
        if v > 3:
            return "line_overflow", num_classes
        c01[k01] = v

        k02 = (r0, r2)
        v = c02.get(k02, 0) + 1
        if v > 3:
            return "line_overflow", num_classes
        c02[k02] = v

        k12 = (r1, r2)
        v = c12.get(k12, 0) + 1
        if v > 3:
            return "line_overflow", num_classes
        c12[k12] = v

    # 3. Exact plane capacity check: >9 symbols sharing any 1-coordinate class
    p_cnt0: dict[int, int] = {}
    p_cnt1: dict[int, int] = {}
    p_cnt2: dict[int, int] = {}
    for ch in range(27):
        b = ch * 3
        r0, r1, r2 = roots[b], roots[b + 1], roots[b + 2]
        v = p_cnt0.get(r0, 0) + 1
        if v > 9:
            return "plane_overflow", num_classes
        p_cnt0[r0] = v

        v = p_cnt1.get(r1, 0) + 1
        if v > 9:
            return "plane_overflow", num_classes
        p_cnt1[r1] = v

        v = p_cnt2.get(r2, 0) + 1
        if v > 9:
            return "plane_overflow", num_classes
        p_cnt2[r2] = v

    return "consistent", num_classes


def verify_part_a() -> None:
    """Verify round-trip and zero false-positive contradictions across all Part A variants."""
    rng = random.Random(52)
    synth_pt_list = [STD_ALPHABET[rng.randrange(26)] for _ in range(N_LEN)]
    for pos, ch in CRIB_CHARS.items():
        synth_pt_list[pos] = ch
    synth_pt = "".join(synth_pt_list)
    cube = KRYPTOS_ALPHABET + EXTRA_CHAR

    for po_name, po in PLANE_ORDERS:
        for mode in BASE_READ_MODES:
            for p in (5, 7, 13, 31, 97):
                ct = trifid_variant_encrypt(synth_pt, cube, p, po, mode)
                pt_back = trifid_variant_decrypt(ct, cube, p, po, mode)
                assert pt_back == synth_pt, f"Round-trip failed: {po_name}/{mode}/p={p}"
                ct_ids = [CHAR27_TO_ID[c] for c in ct]
                status, _ = union_find_check_variant(ct_ids, CRIB_ITEMS, p, po, mode)
                assert status == "consistent", (
                    f"False contradiction ({status}) on genuine {po_name}/{mode}/p={p}"
                )
        for p, s in ((5, 1), (5, 7), (11, 17), (24, 35), (97, 100)):
            ct = trifid_variant_encrypt(synth_pt, cube, p, po, "shifted-trit-stream", s)
            pt_back = trifid_variant_decrypt(ct, cube, p, po, "shifted-trit-stream", s)
            assert pt_back == synth_pt, f"Round-trip failed: {po_name}/shift={s}/p={p}"
            ct_ids = [CHAR27_TO_ID[c] for c in ct]
            status, _ = union_find_check_variant(
                ct_ids, CRIB_ITEMS, p, po, "shifted-trit-stream", s
            )
            assert status == "consistent", (
                f"False contradiction ({status}) on genuine {po_name}/shift={s}/p={p}"
            )


def run_part_a() -> dict[str, Any]:
    """Run exact Union-Find elimination across all non-standard Trifid variants + fixed-cube check."""
    t0 = time.perf_counter()

    mode_stats: dict[str, dict[str, int]] = {}
    survivors_base: list[dict[str, Any]] = []
    survivors_shift_2p: list[dict[str, Any]] = []

    total_tested = 0
    total_cell = 0
    total_line = 0
    total_plane = 0
    total_consistent = 0

    # 1. Base read modes (6 plane orders x 6 modes x 95 periods = 3,420)
    for mode in BASE_READ_MODES:
        st = {"tested": 0, "cell_collision": 0, "line_overflow": 0, "plane_overflow": 0, "consistent": 0}
        for po_name, po in PLANE_ORDERS:
            for p in range(3, N_LEN + 1):
                status, n_cls = union_find_check_variant(CT_IDS27, CRIB_ITEMS, p, po, mode)
                st["tested"] += 1
                st[status] += 1
                total_tested += 1
                if status == "cell_collision":
                    total_cell += 1
                elif status == "line_overflow":
                    total_line += 1
                elif status == "plane_overflow":
                    total_plane += 1
                else:
                    total_consistent += 1
                    survivors_base.append({
                        "plane_order": po_name,
                        "mode": mode,
                        "period": p,
                        "shift": 0,
                        "num_classes": n_cls,
                    })
        mode_stats[mode] = st

    # 2. Shifted trit-stream (s = 1..2p-1) and remainder (s = 2p..3p-1) across all 6 plane orders x p = 3..97
    st_shift_2p = {"tested": 0, "cell_collision": 0, "line_overflow": 0, "plane_overflow": 0, "consistent": 0}
    st_shift_3p = {"tested": 0, "cell_collision": 0, "line_overflow": 0, "plane_overflow": 0, "consistent": 0}
    for po_name, po in PLANE_ORDERS:
        for p in range(3, N_LEN + 1):
            for s in range(1, 3 * p):
                status, n_cls = union_find_check_variant(
                    CT_IDS27, CRIB_ITEMS, p, po, "shifted-trit-stream", s
                )
                bucket = st_shift_2p if s < 2 * p else st_shift_3p
                bucket["tested"] += 1
                bucket[status] += 1
                total_tested += 1
                if status == "cell_collision":
                    total_cell += 1
                elif status == "line_overflow":
                    total_line += 1
                elif status == "plane_overflow":
                    total_plane += 1
                else:
                    total_consistent += 1
                    survivors_shift_2p.append({
                        "plane_order": po_name,
                        "mode": "shifted-trit-stream",
                        "period": p,
                        "shift": s,
                        "num_classes": n_cls,
                    })
    mode_stats["shifted-trit-stream(1..2p-1)"] = st_shift_2p
    mode_stats["shifted-trit-stream(2p..3p-1)"] = st_shift_3p

    # 3. Fixed-cube decryption check on all base-mode survivors (plus sample of shifted survivors)
    fixed_cubes = [
        ("STD+#", STD_ALPHABET + EXTRA_CHAR),
        ("KRYPTOS+#", KRYPTOS_ALPHABET + EXTRA_CHAR),
        ("PALIMPSEST(KRY)+#", make_keyed_alphabet("PALIMPSEST", KRYPTOS_ALPHABET) + EXTRA_CHAR),
        ("ABSCISSA(KRY)+#", make_keyed_alphabet("ABSCISSA", KRYPTOS_ALPHABET) + EXTRA_CHAR),
        ("BERLINCLOCK(KRY)+#", make_keyed_alphabet("BERLINCLOCK", KRYPTOS_ALPHABET) + EXTRA_CHAR),
    ]
    po_lookup = dict(PLANE_ORDERS)
    fixed_tested = 0
    best_crib = 0
    best_ioc = 0.0
    best_rec: dict[str, Any] | None = None

    # Evaluate all base survivors + up to 400 shifted survivors with smallest num_classes (most constrained)
    eval_list = list(survivors_base) + sorted(survivors_shift_2p, key=lambda r: r["num_classes"])[:400]
    for item in eval_list:
        po = po_lookup[item["plane_order"]]
        for cname, cube in fixed_cubes:
            pt = trifid_variant_decrypt(
                K4_CIPHERTEXT, cube, item["period"], po, item["mode"], item["shift"]
            )
            cribs, _ = check_cribs(pt)
            ioc = index_of_coincidence(pt)
            fixed_tested += 1
            if cribs > best_crib or (cribs == best_crib and ioc > best_ioc):
                best_crib = cribs
                best_ioc = ioc
                best_rec = {
                    **item,
                    "cube": cname,
                    "cribs": cribs,
                    "ioc": round(ioc, 5),
                    "pt_preview": pt[:45],
                }

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 3),
        "uf_total_tested": total_tested,
        "uf_eliminated_total": total_cell + total_line + total_plane,
        "uf_cell_collision": total_cell,
        "uf_line_overflow": total_line,
        "uf_plane_overflow": total_plane,
        "uf_consistent_survivors": total_consistent,
        "uf_elimination_rate_pct": round(100.0 * (total_cell + total_line + total_plane) / total_tested, 3),
        "mode_stats": mode_stats,
        "base_survivors_count": len(survivors_base),
        "base_survivors_sample": survivors_base[:15],
        "shifted_survivors_count": len(survivors_shift_2p),
        "fixed_cube_tested": fixed_tested,
        "fixed_cube_crib_best": best_crib,
        "fixed_cube_ioc_best": round(best_ioc, 5),
        "fixed_cube_best_rec": best_rec,
    }


# =============================================================================
# Part B: Transposed-Key Vigenere / Quagmire
# =============================================================================


def build_columnar_perms(n: int = N_LEN, max_w: int = 7) -> tuple[np.ndarray, list[str]]:
    """Build all columnar transposition permutations (forward & inverse) for w = 2..max_w.

    Each perm p satisfies: transposed_key[i] = base_key[p[i]].
    Returns (perms_array of shape (M, n) uint8, labels list of length M).
    """
    perms: list[list[int]] = []
    labels: list[str] = []
    seen: set[bytes] = set()

    for w in range(2, max_w + 1):
        # Precompute column lengths for length n
        base_rows, rem = divmod(n, w)
        col_indices = [
            [r * w + c for r in range(base_rows + (1 if c < rem else 0))]
            for c in range(w)
        ]
        for order in itertools.permutations(range(w)):
            # Forward columnar: write row-by-row, read col-by-col in `order`
            fwd: list[int] = []
            for c in order:
                fwd.extend(col_indices[c])
            b_fwd = bytes(fwd)
            if b_fwd not in seen:
                seen.add(b_fwd)
                perms.append(fwd)
                labels.append(f"col_fwd_w{w}_{''.join(map(str, order))}")

            # Inverse columnar: write col-by-col in `order`, read row-by-row
            inv = [0] * n
            for pos, src in enumerate(fwd):
                inv[src] = pos
            b_inv = bytes(inv)
            if b_inv not in seen:
                seen.add(b_inv)
                perms.append(inv)
                labels.append(f"col_inv_w{w}_{''.join(map(str, order))}")

    return np.array(perms, dtype=np.uint8), labels


def _grid_rotate_perm(n: int, cols: int, rot_cw: int) -> list[int]:
    """Write indices 0..n-1 row-by-row into ceil(n/cols) x cols grid, rotate CW by rot_cw*90 deg, read row-by-row."""
    rows = (n + cols - 1) // cols
    grid: list[list[int]] = [[-1] * cols for _ in range(rows)]
    for idx in range(n):
        grid[idx // cols][idx % cols] = idx

    cur = grid
    for _ in range(rot_cw % 4):
        r_len = len(cur)
        c_len = len(cur[0])
        cur = [[cur[r_len - 1 - r][c] for r in range(r_len)] for c in range(c_len)]

    return [cell for row in cur for cell in row if cell != -1]


def build_k3_rotation_perms(n: int = N_LEN) -> tuple[np.ndarray, list[str]]:
    """Build K3-style single and double matrix rotation permutations of length n."""
    perms: list[list[int]] = []
    labels: list[str] = []
    seen: set[bytes] = set()

    # Single rotations (90 CW, 180, 270 CW) for widths 2..48
    for w in range(2, 49):
        for rot in (1, 2, 3):
            p = _grid_rotate_perm(n, w, rot)
            bp = bytes(p)
            if bp not in seen:
                seen.add(bp)
                perms.append(p)
                labels.append(f"rot{rot*90}_w{w}")

    # Double rotations (K3-style: rotate CW in w1, refill into w2, rotate CW again)
    widths_double = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19, 24, 31, 32]
    for w1 in widths_double:
        p1 = _grid_rotate_perm(n, w1, 1)
        for w2 in widths_double:
            for r2 in (1, 3):
                p2 = _grid_rotate_perm(n, w2, r2)
                comp = [p1[idx] for idx in p2]
                bc = bytes(comp)
                if bc not in seen:
                    seen.add(bc)
                    perms.append(comp)
                    labels.append(f"drot_w{w1}_cw_w{w2}_r{r2*90}")

    return np.array(perms, dtype=np.uint8), labels


def _k3_336_rotate_text(text336: str, invert: bool = False) -> str:
    """Apply K3's exact 336-char double rotation (14x24 CW -> 42x8 CW), or its inverse."""
    assert len(text336) == 336
    items = list(text336)

    def to_grid(seq: list[str], r: int, c: int) -> list[list[str]]:
        return [seq[i * c : (i + 1) * c] for i in range(r)]

    def rot_cw(g: list[list[str]]) -> list[list[str]]:
        r, c = len(g), len(g[0])
        return [[g[r - 1 - i][j] for i in range(r)] for j in range(c)]

    def rot_ccw(g: list[list[str]]) -> list[list[str]]:
        r, c = len(g), len(g[0])
        return [[g[i][c - 1 - j] for i in range(r)] for j in range(c)]

    def flat(g: list[list[str]]) -> list[str]:
        return [x for row in g for x in row]

    if not invert:
        g1 = rot_cw(to_grid(items, 14, 24))
        g2 = rot_cw(to_grid(flat(g1), 42, 8))
        return "".join(flat(g2))
    else:
        g1 = rot_ccw(to_grid(items, 8, 42))
        g2 = rot_ccw(to_grid(flat(g1), 24, 14))
        return "".join(flat(g2))


def build_key_sources() -> list[tuple[str, str]]:
    """Build 97-char base key sources from Kryptos keywords and K1/K2/K3/Berlin/Carter texts."""
    sources: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, text: str) -> None:
        clean = "".join(ch for ch in text.upper() if "A" <= ch <= "Z")
        if not clean:
            return
        if len(clean) < N_LEN:
            clean = (clean * ((N_LEN // len(clean)) + 1))[:N_LEN]
        else:
            clean = clean[:N_LEN]
        if clean not in seen:
            seen.add(clean)
            sources.append((name, clean))

    # 1. Core repeating keywords (ALL phase rotations for the 7 primary keywords)
    core_keywords = [
        "PALIMPSEST",
        "ABSCISSA",
        "KRYPTOS",
        "BERLINCLOCK",
        "EASTNORTHEAST",
        "MENGENLEHREUHR",
        "WELTZEITUHR",
    ]
    for kw in core_keywords:
        for ph in range(len(kw)):
            rot_kw = kw[ph:] + kw[:ph]
            add(f"kw:{kw}[+{ph}]", rot_kw)

    # Extra thematic repeating keywords (phase 0)
    extra_keywords = [
        "KRYPTOSPALIMPSEST",
        "PALIMPSESTABSCISSA",
        "LAYERTWO",
        "SHADOW",
        "LUCID",
        "BERLIN",
        "CLOCK",
        "LANGLEY",
        "SANBORN",
        "SCHEIDT",
        "ALEXANDERPLATZ",
        "TUTANKHAMUN",
        "CARTER",
        "EGYPT",
        "COMPASS",
        "LODESTONE",
        "IQLUSION",
        "UNDERGRUUND",
        "DESPARATLY",
    ]
    for kw in extra_keywords:
        add(f"kw:{kw}", kw)

    # 2. K1 / K2 / K3 Plaintexts & Ciphertexts (and K3-rotated 336-char versions)
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k3_pt = decrypt_k3_steps()["plaintext"]
    k1_ct = K1_CIPHERTEXT
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k3_ct = K3_CIPHERTEXT_RAW.replace("?", "")

    # K1 PT & CT (all 63 phase offsets of K1_PT, plus K1_CT offset 0)
    for off in range(0, len(k1_pt), 1):
        add(f"K1_PT[+{off}]", k1_pt[off:] + k1_pt[:off])
    add("K1_CT", k1_ct)

    # K2 PT (every 10-char offset + end + semantic clause starts + K3-336-rotated)
    for off in range(0, len(k2_pt) - N_LEN + 1, 5):
        add(f"K2_PT[+{off}]", k2_pt[off : off + N_LEN])
    add("K2_PT_tail", k2_pt[-N_LEN:])
    for anchor in ("THEINFORMATION", "DOESLANGLEY", "WHOKNOWS", "THIRTYEIGHT", "SEVENTYSEVEN"):
        idx = k2_pt.find(anchor)
        if idx >= 0:
            add(f"K2_PT@{anchor}", k2_pt[idx:])
    k2_rot_fwd = _k3_336_rotate_text(k2_pt[:336], invert=False)
    k2_rot_inv = _k3_336_rotate_text(k2_pt[:336], invert=True)
    add("K2_PT_k3rot_fwd[:97]", k2_rot_fwd[:N_LEN])
    add("K2_PT_k3rot_fwd[-97:]", k2_rot_fwd[-N_LEN:])
    add("K2_PT_k3rot_inv[:97]", k2_rot_inv[:N_LEN])
    add("K2_PT_k3rot_inv[-97:]", k2_rot_inv[-N_LEN:])
    add("K2_CT[:97]", k2_ct[:N_LEN])
    add("K2_CT[-97:]", k2_ct[-N_LEN:])

    # K3 PT (every 5-char offset + tail + K3_CT + reverse K3_PT)
    for off in range(0, len(k3_pt) - N_LEN + 1, 5):
        add(f"K3_PT[+{off}]", k3_pt[off : off + N_LEN])
    add("K3_PT_tail", k3_pt[-N_LEN:])
    add("K3_PT_rev[:97]", k3_pt[::-1][:N_LEN])
    add("K3_CT[:97]", k3_ct[:N_LEN])
    add("K3_CT[-97:]", k3_ct[-N_LEN:])

    # Concatenated K1+K2+K3 and reversed
    k123_pt = k1_pt + k2_pt + k3_pt
    add("K123_PT[:97]", k123_pt[:N_LEN])
    add("K123_PT[-97:]", k123_pt[-N_LEN:])

    return sources


def run_part_b() -> dict[str, Any]:
    """Vectorized sweep of Transposed-Key Vigenere/Quagmire across 6 cipher modes."""
    t0 = time.perf_counter()

    # Build all transposition permutations
    col_perms, col_labels = build_columnar_perms(N_LEN, max_w=7)
    rot_perms, rot_labels = build_k3_rotation_perms(N_LEN)

    all_perms = np.vstack([col_perms, rot_perms])
    all_labels = col_labels + rot_labels
    n_perms = all_perms.shape[0]

    # Slice to the 24 crib positions for ultra-fast scoring
    crib_pos_arr = np.array(CRIB_POSITIONS, dtype=np.int32)
    perms_crib = all_perms[:, crib_pos_arr]  # shape (n_perms, 24)

    # Precompute required 24 key letters (in STD 0..25 encoding) for each of the 6 modes
    # Mode formulas (all in alphabet A):
    #   Vig:  P = (C - K) mod 26  <=>  K = (C - P) mod 26
    #   Beau: P = (K - C) mod 26  <=>  K = (C + P) mod 26
    #   Var:  P = (C + K) mod 26  <=>  K = (P - C) mod 26
    std_idx = {ch: i for i, ch in enumerate(STD_ALPHABET)}
    kry_idx = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

    modes: list[tuple[str, str, str]] = [
        ("STD_Vig", STD_ALPHABET, "vig"),
        ("STD_Beau", STD_ALPHABET, "beau"),
        ("STD_Var", STD_ALPHABET, "var"),
        ("KRY_Vig", KRYPTOS_ALPHABET, "vig"),
        ("KRY_Beau", KRYPTOS_ALPHABET, "beau"),
        ("KRY_Var", KRYPTOS_ALPHABET, "var"),
    ]

    req_keys = np.zeros((6, 1, TOTAL_CRIBS), dtype=np.uint8)
    for m_idx, (_, alpha, op) in enumerate(modes):
        amap = std_idx if alpha == STD_ALPHABET else kry_idx
        for j, pos in enumerate(CRIB_POSITIONS):
            c_v = amap[K4_CIPHERTEXT[pos]]
            p_v = amap[CRIB_CHARS[pos]]
            if op == "vig":
                k_v = (c_v - p_v) % 26
            elif op == "beau":
                k_v = (c_v + p_v) % 26
            else:
                k_v = (p_v - c_v) % 26
            # Convert required key letter back to STD 0..25 id so we compare directly against base_key_std
            req_keys[m_idx, 0, j] = std_idx[alpha[k_v]]

    # Precompute full K4 CT indices for both alphabets (for full decryption of top hits)
    ct_std = np.array([std_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)
    ct_kry = np.array([kry_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)
    std_to_kry = np.array([kry_idx[ch] for ch in STD_ALPHABET], dtype=np.int32)

    def decrypt_full(base_key_std: np.ndarray, perm_idx: int, mode_idx: int) -> str:
        t_key_std = base_key_std[all_perms[perm_idx]]
        _, alpha, op = modes[mode_idx]
        if alpha == STD_ALPHABET:
            c_arr = ct_std
            k_arr = t_key_std.astype(np.int32)
        else:
            c_arr = ct_kry
            k_arr = std_to_kry[t_key_std]
        if op == "vig":
            p_arr = (c_arr - k_arr) % 26
        elif op == "beau":
            p_arr = (k_arr - c_arr) % 26
        else:
            p_arr = (c_arr + k_arr) % 26
        return "".join(alpha[v] for v in p_arr)

    sources = build_key_sources()
    total_tested = len(sources) * n_perms * 6

    best_crib = -1
    best_ioc = -1.0
    top_hits: list[dict[str, Any]] = []

    for src_name, src_text in sources:
        base_std = np.fromiter((std_idx[ch] for ch in src_text), dtype=np.uint8, count=N_LEN)
        k_mat = base_std[perms_crib]  # shape (n_perms, 24)
        # Compare against all 6 modes at once: shape (6, n_perms)
        scores = np.sum(k_mat[None, :, :] == req_keys, axis=2, dtype=np.uint8)
        max_s = int(scores.max())

        if max_s >= max(7, best_crib):
            hit_modes, hit_perms = np.where(scores >= max(7, best_crib))
            for m_i, p_i in zip(hit_modes.tolist(), hit_perms.tolist()):
                s_val = int(scores[m_i, p_i])
                pt = decrypt_full(base_std, p_i, m_i)
                ioc = index_of_coincidence(pt)
                mll = monogram_log_likelihood(pt)
                if s_val > best_crib or (s_val == best_crib and ioc > best_ioc):
                    best_crib = s_val
                    best_ioc = ioc
                top_hits.append({
                    "cribs": s_val,
                    "ioc": round(ioc, 5),
                    "mll": round(mll, 4),
                    "mode": modes[m_i][0],
                    "source": src_name,
                    "transposition": all_labels[p_i],
                    "pt_preview": pt[:50],
                })

    top_hits.sort(key=lambda r: (r["cribs"], r["ioc"], r["mll"]), reverse=True)

    # Sanity check: verify a synthetic transposed-key Vigenere hits 24/24
    synth_key = np.fromiter((std_idx[ch] for ch in ("PALIMPSEST" * 10)[:N_LEN]), dtype=np.uint8)
    test_perm_idx = 123
    t_key = synth_key[all_perms[test_perm_idx]]
    # Check that req_keys matches our decrypt_full on K4 with that key
    pt_check = decrypt_full(synth_key, test_perm_idx, 3)  # KRY_Vig
    direct_cribs, _ = check_cribs(pt_check)
    vec_cribs = int(np.sum(synth_key[perms_crib[test_perm_idx]] == req_keys[3, 0]))
    assert direct_cribs == vec_cribs, f"Part B vec mismatch: {direct_cribs} != {vec_cribs}"

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 3),
        "num_sources": len(sources),
        "num_col_perms": int(col_perms.shape[0]),
        "num_rot_perms": int(rot_perms.shape[0]),
        "num_total_perms": int(n_perms),
        "num_modes": 6,
        "total_tested": int(total_tested),
        "crib_best": int(best_crib),
        "ioc_at_best": round(best_ioc, 5),
        "top_hits": top_hits[:12],
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=== Experiment H52: Non-Standard Trifid Variants & Transposed-Key Vigenere ===")

    verify_part_a()
    print("[OK] Part A self-verification passed (all 6 plane orders x 7 read modes round-trip & 0 false positives).")

    res_a = run_part_a()
    print(f"\n--- Part A: Non-Standard Trifid (ALL 27! Cubes, Union-Find Exact Closure) [{res_a['elapsed_s']}s] ---")
    print(f"Total UF configs tested : {res_a['uf_total_tested']:,}")
    print(
        f"Eliminated (ALL 27!)    : {res_a['uf_eliminated_total']:,} "
        f"({res_a['uf_elimination_rate_pct']}%) "
        f"[cell={res_a['uf_cell_collision']:,}, line={res_a['uf_line_overflow']:,}, plane={res_a['uf_plane_overflow']:,}]"
    )
    print(f"Surviving (UF-consistent): {res_a['uf_consistent_survivors']:,}")
    for m_name, st in res_a["mode_stats"].items():
        elim = st["cell_collision"] + st["line_overflow"] + st["plane_overflow"]
        print(
            f"  {m_name:30s}: tested={st['tested']:6,d} | elim={elim:6,d} "
            f"(cell={st['cell_collision']:5,d}, line={st['line_overflow']:4,d}, plane={st['plane_overflow']:3,d}) "
            f"| survivors={st['consistent']:5,d}"
        )
    print(
        f"Fixed-cube check on survivors: tested={res_a['fixed_cube_tested']:,}, "
        f"crib_best={res_a['fixed_cube_crib_best']}/24, ioc={res_a['fixed_cube_ioc_best']}"
    )
    if res_a["fixed_cube_best_rec"]:
        print(f"  Best fixed-cube rec: {res_a['fixed_cube_best_rec']}")

    res_b = run_part_b()
    print(f"\n--- Part B: Transposed-Key Vigenere / Quagmire [{res_b['elapsed_s']}s] ---")
    print(
        f"Sources={res_b['num_sources']}, Perms={res_b['num_total_perms']:,} "
        f"(col={res_b['num_col_perms']:,}, rot={res_b['num_rot_perms']:,}), Modes=6"
    )
    print(f"Total tested : {res_b['total_tested']:,}")
    print(f"crib_best    : {res_b['crib_best']}/24 (IoC={res_b['ioc_at_best']})")
    print("Top hits:")
    for h in res_b["top_hits"][:8]:
        print(
            f"  cribs={h['cribs']:2d}/24 ioc={h['ioc']:.5f} mll={h['mll']:.3f} "
            f"{h['mode']:8s} src={h['source']:22s} trans={h['transposition']}"
        )

    total_time = round(time.perf_counter() - t_start, 3)
    print(f"\nTotal runtime: {total_time}s")

    # Summary JSON block for clean parsing
    summary = {
        "total_runtime_s": total_time,
        "total_tested_combined": res_a["uf_total_tested"] + res_a["fixed_cube_tested"] + res_b["total_tested"],
        "part_a": res_a,
        "part_b": res_b,
    }
    print("\nJSON_SUMMARY_START")
    print(json.dumps(summary, indent=2))
    print("JSON_SUMMARY_END")


if __name__ == "__main__":
    main()
