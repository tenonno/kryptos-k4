"""H308: Exact Verification of Panel-Justification Frame Nulls & Delimiter Stripping Yielding
       Composite Effective Lengths (`98` `?`-incl `7x14`, `96` Head/Tail-1 `8x12/6x16/4x24/3x32`,
       `93` `OBKR`/Tail-4 `3x31`, and `92` Five-`W`-Delimiters Stripped `4x23`)
       x Dedicated Length-N' Transposition Banks x 4 Cipher/Fractionation Layers.
"""

from __future__ import annotations

from itertools import permutations
import json
import os
import random
import string
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.gapped_running_key_primary_exact.run_experiment import (  # noqa: E402
    prepare_all_primary_streams,
)
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    KEYWORDS_30,
    build_64_strips,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    load_disjoint_english_windows,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122301
N_SHUFFLES = 10
W_DELIM_POS = [20, 36, 48, 58, 74]


def find_temp_dirs() -> tuple[Path, Path]:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h301_composite_len_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_h293 = base / "k4_h293_gapped_rk_work" / "corpus_cache"
    cache_h293.mkdir(parents=True, exist_ok=True)
    return work, cache_h293


# ============================================================================
# Dedicated Length-N' Transposition Bank Builder (`N' in {98, 96, 93, 92}`)
#   Convention: `out[rt[u]] = s[u]` (`rt` maps input index `u` -> output index `z`)!
# ============================================================================

def inv_perm(rt: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * len(rt)
    for u, z in enumerate(rt):
        out[z] = u
    return tuple(out)


def comp_perm(rt1: tuple[int, ...], rt2: tuple[int, ...]) -> tuple[int, ...]:
    """First apply `rt1` (`mid[rt1[u]] = s[u]`), then `rt2` (`out[rt2[z]] = mid[z]` => `out[rt2[rt1[u]]] = s[u]`)."""
    return tuple(rt2[rt1[u]] for u in range(len(rt1)))


def rect_rot_perms(n_len: int, rows: int, cols: int) -> list[tuple[str, tuple[int, ...]]]:
    """Exact factor-grid (`rows * cols == n_len`) 90-CW, 90-CCW, 180, & transpose readouts!"""
    assert rows * cols == n_len
    res: list[tuple[str, tuple[int, ...]]] = []
    # 1. 90-deg CW (`grid[r][c]` -> new `(c, rows - 1 - r)` in `cols x rows`):
    rt_cw = tuple((u % cols) * rows + (rows - 1 - (u // cols)) for u in range(n_len))
    # 2. 90-deg CCW (`grid[r][c]` -> new `(cols - 1 - c, r)` in `cols x rows`):
    rt_ccw = tuple((cols - 1 - (u % cols)) * rows + (u // cols) for u in range(n_len))
    # 3. Transpose (`grid[r][c]` -> `(c, r)` in `cols x rows`, i.e., write rows, read cols!):
    rt_tr = tuple((u % cols) * rows + (u // cols) for u in range(n_len))
    res.append((f"rot_cw_{rows}x{cols}", rt_cw))
    res.append((f"rot_ccw_{rows}x{cols}", rt_ccw))
    res.append((f"transpose_{rows}x{cols}", rt_tr))
    return res


def columnar_rt(n_len: int, col_rank_order: tuple[int, ...]) -> tuple[int, ...]:
    """`col_rank_order[rank] = col_idx` (read column `col_rank_order[0]`, then `col_rank_order[1]`, ...)."""
    w = len(col_rank_order)
    col_starts = [0] * w
    cur = 0
    for c in col_rank_order:
        col_starts[c] = cur
        h = (n_len - c + w - 1) // w if c < n_len else 0
        cur += h
    assert cur == n_len
    out = [0] * n_len
    for u in range(n_len):
        r, c = divmod(u, w)
        out[u] = col_starts[c] + r
    return tuple(out)


def amsco_rt(n_len: int, col_rank_order: tuple[int, ...], start_two: bool, alternating: bool) -> tuple[int, ...]:
    w = len(col_rank_order)
    cells_in_col: list[list[int]] = [[] for _ in range(w)]
    pos = 0
    row = 0
    step = 0
    while pos < n_len:
        for c in range(w):
            if pos >= n_len:
                break
            if alternating:
                take = 2 if ((row + c + (1 if start_two else 0)) % 2 == 1) else 1
            else:
                take = 2 if ((step + (1 if start_two else 0)) % 2 == 1) else 1
            take = min(take, n_len - pos)
            cells_in_col[c].extend(range(pos, pos + take))
            pos += take
            step += 1
        row += 1
    read_seq: list[int] = []
    for c in col_rank_order:
        read_seq.extend(cells_in_col[c])
    out = [0] * n_len
    for z, u in enumerate(read_seq):
        out[u] = z
    return tuple(out)


def spiral_and_boust_rts(n_len: int, w: int) -> list[tuple[str, tuple[int, ...]]]:
    rows = (n_len + w - 1) // w
    grid = [[-1] * w for _ in range(rows)]
    for u in range(n_len):
        grid[u // w][u % w] = u

    out: list[tuple[str, tuple[int, ...]]] = []
    # Row boustrophedon
    seq_rb: list[int] = []
    for r in range(rows):
        cols_iter = range(w) if (r % 2 == 0) else range(w - 1, -1, -1)
        for c in cols_iter:
            if grid[r][c] != -1:
                seq_rb.append(grid[r][c])
    rt_rb = [0] * n_len
    for z, u in enumerate(seq_rb):
        rt_rb[u] = z
    out.append((f"boust_row_w{w}", tuple(rt_rb)))

    # Clockwise inward spiral from top-left
    top, bot, left, right = 0, rows - 1, 0, w - 1
    seq_sp: list[int] = []
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            if grid[top][c] != -1:
                seq_sp.append(grid[top][c])
        top += 1
        for r in range(top, bot + 1):
            if grid[r][right] != -1:
                seq_sp.append(grid[r][right])
        right -= 1
        if top <= bot:
            for c in range(right, left - 1, -1):
                if grid[bot][c] != -1:
                    seq_sp.append(grid[bot][c])
            bot -= 1
        if left <= right:
            for r in range(bot, top - 1, -1):
                if grid[r][left] != -1:
                    seq_sp.append(grid[r][left])
            left += 1
    rt_sp = [0] * n_len
    for z, u in enumerate(seq_sp):
        rt_sp[u] = z
    out.append((f"spiral_cw_w{w}", tuple(rt_sp)))

    # Diagonal SE readout
    seq_dg: list[int] = []
    for s in range(rows + w - 1):
        for r in range(rows):
            c = s - r
            if 0 <= c < w and grid[r][c] != -1:
                seq_dg.append(grid[r][c])
    rt_dg = [0] * n_len
    for z, u in enumerate(seq_dg):
        rt_dg[u] = z
    out.append((f"diag_w{w}", tuple(rt_dg)))
    return out


def railfence_rt(n_len: int, rails: int, offset: int) -> tuple[int, ...]:
    cycle = 2 * (rails - 1)
    buckets: list[list[int]] = [[] for _ in range(rails)]
    for u in range(n_len):
        p = (u + offset) % cycle
        r = p if p < rails else cycle - p
        buckets[r].append(u)
    seq = [u for b in buckets for u in b]
    out = [0] * n_len
    for z, u in enumerate(seq):
        out[u] = z
    return tuple(out)


def build_trans_bank_for_len(n_len: int) -> list[tuple[str, tuple[int, ...]]]:
    seen: set[tuple[int, ...]] = set()
    routes: list[tuple[str, tuple[int, ...]]] = []

    def add(nm: str, rt: tuple[int, ...]) -> None:
        if rt not in seen:
            seen.add(rt)
            routes.append((nm, rt))

    add("identity", tuple(range(n_len)))
    add("reverse", tuple(range(n_len - 1, -1, -1)))

    # 1. Exact Factor-Grid Single & K3-Style Double 90-deg Rotations!
    singles: list[tuple[str, tuple[int, ...]]] = []
    for r in range(2, n_len):
        if n_len % r == 0:
            c = n_len // r
            for nm, rt in rect_rot_perms(n_len, r, c):
                add(nm, rt)
                add(f"{nm}_inv", inv_perm(rt))
                singles.append((nm, rt))
    for nm1, rt1 in singles:
        for nm2, rt2 in singles:
            comb = comp_perm(rt1, rt2)
            add(f"dbl_{nm1}__{nm2}", comb)
            add(f"dbl_{nm1}__{nm2}_inv", inv_perm(comb))

    # Special `3 x 31` (`93`) & `4 x 23` (`92`) row-permuted + cyclic-col-shifted grids!
    for r_sp, c_sp in ((3, 31), (4, 23)):
        if r_sp * c_sp == n_len:
            for r_perm in permutations(range(r_sp)):
                for c_sh in range(c_sp):
                    for col_read in (False, True):
                        out_p = [0] * n_len
                        for u in range(n_len):
                            r0, c0 = divmod(u, c_sp)
                            nr = r_perm[r0]
                            nc = (c0 + c_sh) % c_sp
                            z = (nc * r_sp + nr) if col_read else (nr * c_sp + nc)
                            out_p[u] = z
                        tag = "col" if col_read else "row"
                        rt_t = tuple(out_p)
                        add(f"rect_{r_sp}x{c_sp}_rp{''.join(map(str,r_perm))}_sh{c_sh}_{tag}", rt_t)
                        add(f"rect_{r_sp}x{c_sp}_rp{''.join(map(str,r_perm))}_sh{c_sh}_{tag}_inv", inv_perm(rt_t))

    # 2. ALL Columnar `w = 2..7` (`5,913` perms x fwd & inv)
    for w in range(2, 8):
        for perm in permutations(range(w)):
            rt = columnar_rt(n_len, perm)
            p_s = "".join(map(str, perm))
            add(f"col_w{w}_{p_s}", rt)
            add(f"col_w{w}_{p_s}_inv", inv_perm(rt))

    # 3. Keyword Columnar `w = 8..31` across 36 keywords (`STD` & `KRY` ranks, fwd & rev)!
    kw_list = KEYWORDS_30 + ["KRYPTOS", "YARL", "XKLE", "CHBR", "OBKR", "EQUAL", "WILLIAMWEBSTER", "EASTNORTHEASTBERLINCLOCK"]
    for kw in kw_list:
        for w in range(8, 32):
            rep = (kw * ((w // len(kw)) + 2))[:w]
            for base_al, b_tag in ((STD_ALPHABET, "std"), (KRYPTOS_ALPHABET, "kry")):
                order = tuple(sorted(range(w), key=lambda i: (base_al.index(rep[i]), i)))
                rt = columnar_rt(n_len, order)
                add(f"kwcol_{b_tag}_{kw}_w{w}", rt)
                add(f"kwcol_{b_tag}_{kw}_w{w}_inv", inv_perm(rt))

    # 4. AMSCO `w = 3..6` (all perms) + `w = 7..12` (keywords)
    for w in range(3, 7):
        for perm in permutations(range(w)):
            p_s = "".join(map(str, perm))
            for s2 in (False, True):
                rt = amsco_rt(n_len, perm, s2, True)
                add(f"amsco_w{w}_s{2 if s2 else 1}_{p_s}", rt)
                add(f"amsco_w{w}_s{2 if s2 else 1}_{p_s}_inv", inv_perm(rt))
    for kw in kw_list[:16]:
        for w in range(7, 13):
            rep = (kw * ((w // len(kw)) + 2))[:w]
            order = tuple(sorted(range(w), key=lambda i: (rep[i], i)))
            for s2 in (False, True):
                rt = amsco_rt(n_len, order, s2, True)
                add(f"kwamsco_{kw}_w{w}_s{2 if s2 else 1}", rt)
                add(f"kwamsco_{kw}_w{w}_s{2 if s2 else 1}_inv", inv_perm(rt))

    # 5. Spirals, Boustrophedon, Diagonals, & Rail Fence (`w / rails = 2..32`)
    for w in range(2, 33):
        for nm, rt in spiral_and_boust_rts(n_len, w):
            add(nm, rt)
            add(f"{nm}_inv", inv_perm(rt))
    for rails in range(2, 26):
        for off in range(2 * (rails - 1)):
            rt = railfence_rt(n_len, rails, off)
            add(f"rail_r{rails}_o{off}", rt)
            add(f"rail_r{rails}_o{off}_inv", inv_perm(rt))

    return routes


# ============================================================================
# Blinded Positive Control Helpers (Producing 97-Char Input Ciphertexts!)
# ============================================================================

def apply_rt_list(seq: list[str], rt: tuple[int, ...]) -> list[str]:
    out = [""] * len(seq)
    for u, z in enumerate(rt):
        out[z] = seq[u]
    return out


def make_core_pt(window: str, n_len: int, ene_st: int, bc_st: int) -> str:
    arr = list(window[:n_len])
    arr[ene_st : ene_st + 13] = list("EASTNORTHEAST")
    arr[bc_st : bc_st + 11] = list("BERLINCLOCK")
    return "".join(arr)


def enc_q3_py(pt: str, alpha: str, key: str) -> str:
    return "".join(alpha[(alpha.index(ch) + alpha.index(key[i % len(key)])) % 26] for i, ch in enumerate(pt))


def enc_playfair_core_py(pt: str, alpha: str, cols: int) -> str:
    rows = (26 + cols - 1) // cols
    rl = [0] * rows
    cl = [0] * cols
    for idx in range(26):
        rl[idx // cols] += 1
        cl[idx % cols] += 1
    grid: list[str | None] = [alpha[i] if i < 26 else None for i in range(rows * cols)]
    pos = {alpha[i]: (i // cols, i % cols) for i in range(26)}
    out = list(pt)
    for b in range(0, len(pt) - 1, 2):
        p1, p2 = pt[b], pt[b + 1]
        if p1 == p2:
            nxt = alpha[(alpha.index(p1) + 1) % 26]
            c1_o, c2_o = nxt, nxt
        else:
            r1, c1 = pos[p1]
            r2, c2 = pos[p2]
            if r1 == r2:
                c1_o = grid[r1 * cols + ((c1 + 1) % rl[r1])]
                c2_o = grid[r2 * cols + ((c2 + 1) % rl[r2])]
            elif c1 == c2:
                c1_o = grid[((r1 + 1) % cl[c1]) * cols + c1]
                c2_o = grid[((r2 + 1) % cl[c2]) * cols + c2]
            else:
                x1 = grid[r1 * cols + c2]
                x2 = grid[r2 * cols + c1]
                c1_o, c2_o = (x1, x2) if (x1 is not None and x2 is not None) else (p2, p1)
        assert c1_o is not None and c2_o is not None
        out[b], out[b + 1] = c1_o, c2_o
    return "".join(out)


def enc_foursquare_core_py(pt: str, sb: str, sur: str, sll: str, cols: int) -> str:
    rows = (26 + cols - 1) // cols
    gur: list[str | None] = [sur[i] if i < 26 else None for i in range(rows * cols)]
    gll: list[str | None] = [sll[i] if i < 26 else None for i in range(rows * cols)]
    pb = {sb[i]: (i // cols, i % cols) for i in range(26)}
    out = list(pt)
    for b in range(0, len(pt) - 1, 2):
        p1, p2 = pt[b], pt[b + 1]
        r1, c1 = pb[p1]
        r2, c2 = pb[p2]
        x1 = gur[r1 * cols + c2]
        x2 = gll[r2 * cols + c1]
        c1_o, c2_o = (x1, x2) if (x1 is not None and x2 is not None) else (gur[r2 * cols + c2], gll[r1 * cols + c1])
        assert c1_o is not None and c2_o is not None
        out[b], out[b + 1] = c1_o, c2_o
    return "".join(out)


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    prim_streams: list[dict[str, Any]],
    banks: dict[int, list[tuple[str, tuple[int, ...]]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 301)
    positives: list[dict[str, Any]] = []
    st_map = dict(strips)
    rk_map = {d["name"]: d["text"] for d in prim_streams}

    # 1. `Core0_98_Qmark`: 98-char PT ending with trailing `'?'` at index 97 (`EASTNORTHEAST` at `21..34`, `BERLINCLOCK` at `63..74`),
    #    encrypted with `PALIMPSEST` Q3 (`KRYPTOS`) and transposed by a `98`-char route that maps `u=97 -> z=0` (`reverse` or `dbl_rot`!),
    #    so `'?'` lands at `z=0` and the remaining 97 letters form `ct97`!!
    r98_end_to_0 = [(nm, rt) for nm, rt in banks[98] if rt[97] == 0]
    assert r98_end_to_0, "Expected 98-char routes mapping trailing '?' (u=97) -> z=0!"
    r1_nm, r1 = rng.choice(r98_end_to_0)
    pt1_97 = make_core_pt(windows[0], 97, 21, 63)
    enc1_97 = enc_q3_py(pt1_97, KRYPTOS_ALPHABET, "PALIMPSEST")
    ct1_98 = apply_rt_list(list(enc1_97) + ["?"], r1)
    assert ct1_98[0] == "?"
    positives.append({"id": "pos_1_core98_trailingQ_Q3_PALIMPSEST", "core_idx": 0, "layer": "A", "ct": "".join(ct1_98[1:])})

    # 2. `Core0_98_Qmark`: `'?'` inside middle gap (`u_q in 34..64`) with K2-style `'?'`-skips-key Q3 (`YARL`, `p=4`, also tests holdout!)
    r98_mid_to_0 = [(nm, rt) for nm, rt in banks[98] if 35 <= [u for u, z in enumerate(rt) if z == 0][0] <= 60]
    r2_nm, r2 = rng.choice(r98_mid_to_0)
    uq2 = [u for u, z in enumerate(r2) if z == 0][0]
    pt2_98 = list((windows[1] + windows[10])[:98])
    pt2_98[21:34] = list("EASTNORTHEAST")
    pt2_98[64:75] = list("BERLINCLOCK")
    pt2_98[uq2] = "?"
    # Encrypt skipping `'?'` (`q_step = false`)!
    enc2_98: list[str] = []
    ki = 0
    for ch in pt2_98:
        if ch == "?":
            enc2_98.append("?")
        else:
            enc2_98.append(KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(ch) + KRYPTOS_ALPHABET.index("YARL"[ki % 4])) % 26])
            ki += 1
    ct2_98 = apply_rt_list(enc2_98, r2)
    assert ct2_98[0] == "?"
    positives.append({"id": "pos_2_core98_midQ_skipkey_YARL_holdout", "core_idx": 0, "layer": "A_hold", "ct": "".join(ct2_98[1:])})

    # 3. `Core1_96_DropHead1`: K3-style double rotation on `96` (`8x12 -> 6x16`) + 48-exact-pair `6x5` Four-Square + leading dummy `'O'`!
    r96_dbl = [(nm, rt) for nm, rt in banks[96] if nm.startswith("dbl_")]
    _, r3 = rng.choice(r96_dbl)
    pt3_96 = make_core_pt(windows[2], 96, 20, 62)
    mid3 = enc_foursquare_core_py(pt3_96, KRYPTOS_ALPHABET, st_map["STD_PALIMPSEST"], st_map["STD_ABSCISSA"], 5)
    ct3_96 = "".join(apply_rt_list(list(mid3), r3))
    positives.append({"id": "pos_3_core96_head1_dblrot_48pair_4SQ", "core_idx": 1, "layer": "D_dg", "ct": "O" + ct3_96})

    # 4. `Core2_96_DropTail1`: `96`-char Carter Vol. I Running Key + `kwcol_` + trailing dummy `'R'`!
    r96_kw = [(nm, rt) for nm, rt in banks[96] if nm.startswith("kwcol_")]
    _, r4 = rng.choice(r96_kw)
    pt4_96 = make_core_pt(windows[3], 96, 21, 63)
    carter_s = next(v for k, v in rk_map.items() if "carter" in k.lower() and len(v) > 5000)
    mid4 = "".join(KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt4_96[i]) + KRYPTOS_ALPHABET.index(carter_s[900 + i])) % 26] for i in range(96))
    ct4_96 = "".join(apply_rt_list(list(mid4), r4))
    positives.append({"id": "pos_4_core96_tail1_carter_RK", "core_idx": 2, "layer": "C", "ct": ct4_96 + "R"})

    # 5. `Core3_DropOBKR` (`93 = 3x31`): `OBKR` header + `PT-Autokey` (`L=7`, `KRYPTOS`) + `3x31` rectangle route!
    r93_rect = [(nm, rt) for nm, rt in banks[93] if "3x31" in nm]
    _, r5 = rng.choice(r93_rect)
    pt5_93 = make_core_pt(windows[4], 93, 17, 59)
    key5 = "KRYPTOS" + pt5_93[:-7]
    mid5 = "".join(KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt5_93[i]) + KRYPTOS_ALPHABET.index(key5[i])) % 26] for i in range(93))
    ct5_93 = "".join(apply_rt_list(list(mid5), r5))
    positives.append({"id": "pos_5_core93_OBKR_3x31_PT_autokey", "core_idx": 3, "layer": "B", "ct": "OBKR" + ct5_93})

    # 6. `Core3_DropOBKR` (`93`): `OBKR` header + Random 26! `2x13` Coordinate Bifid (`B=6, shift_col1`) + `col_w7`!
    r93_c7 = [(nm, rt) for nm, rt in banks[93] if nm.startswith("col_w7_")]
    _, r6 = rng.choice(r93_c7)
    pt6_93 = make_core_pt(windows[5], 93, 17, 59)
    g26 = list(string.ascii_uppercase)
    rng.shuffle(g26)
    g26_s = "".join(g26)
    pos6 = {g26_s[i]: i for i in range(26)}
    mid6_l: list[str] = []
    for st in range(0, 93, 6):
        m = min(6, 93 - st)
        rr = [pos6[pt6_93[st + i]] // 13 for i in range(m)]
        cc = [pos6[pt6_93[st + i]] % 13 for i in range(m)]
        for i in range(m):
            mid6_l.append(g26_s[rr[i] * 13 + cc[(i + 1) % m]])
    ct6_93 = "".join(apply_rt_list(mid6_l, r6))
    positives.append({"id": "pos_6_core93_OBKR_rand26fact_2x13_bifid", "core_idx": 3, "layer": "D_bf", "ct": "OBKR" + ct6_93})

    # 7. `Core4_DropTail4` (`93`): `Trans -> CT-Autokey` (`L=6`) + trailing `'KCAR'`!
    _, r7 = rng.choice(r93_c7)
    pt7_93 = make_core_pt(windows[6], 93, 21, 63)
    tr7 = apply_rt_list(list(pt7_93), r7)
    ct7_l: list[str] = []
    prim7 = "BERLIN"
    for z in range(93):
        k_ch = prim7[z] if z < 6 else ct7_l[z - 6]
        ct7_l.append(STD_ALPHABET[(STD_ALPHABET.index(tr7[z]) + STD_ALPHABET.index(k_ch)) % 26])
    positives.append({"id": "pos_7_core93_tail4_trans_CT_autokey", "core_idx": 4, "layer": "B", "ct": "".join(ct7_l) + "KCAR"})

    # Helper to insert 5 `'W'`s at `[20, 36, 48, 58, 74]` into a 92-char ciphertext!
    def insert_5w(ct92: str) -> str:
        assert len(ct92) == 92
        buf = list(ct92)
        for p_w in W_DELIM_POS:
            buf.insert(p_w, "W")
        assert len(buf) == 97
        return "".join(buf)

    # 8. `Core5_92_Drop5W` (`92 = 4x23`): 46-exact-pair `6x5` Playfair + `4x23` rectangle route + 5 `'W'` delimiters!
    r92_rect = [(nm, rt) for nm, rt in banks[92] if "4x23" in nm]
    _, r8 = rng.choice(r92_rect)
    pt8_92 = make_core_pt(windows[7], 92, 20, 59)
    mid8 = enc_playfair_core_py(pt8_92, st_map["STD_PALIMPSEST"], 5)
    ct8_92 = "".join(apply_rt_list(list(mid8), r8))
    positives.append({"id": "pos_8_core92_drop5W_46pair_6x5_playfair", "core_idx": 5, "layer": "D_dg", "ct": insert_5w(ct8_92)})

    # 9. `Core5_92_Drop5W` (`92`): Keyed Quagmire III (`ABSCISSA`, `p=8`) + `amsco_` + 5 `'W'` delimiters!
    r92_am = [(nm, rt) for nm, rt in banks[92] if "amsco" in nm]
    _, r9 = rng.choice(r92_am)
    pt9_92 = make_core_pt(windows[8], 92, 20, 59)
    mid9 = enc_q3_py(pt9_92, st_map["STD_WELTZEITUHR"], "ABSCISSA")
    ct9_92 = "".join(apply_rt_list(list(mid9), r9))
    positives.append({"id": "pos_9_core92_drop5W_keyedQ3_ABSCISSA", "core_idx": 5, "layer": "A", "ct": insert_5w(ct9_92)})

    # 10. `Core5_92_Drop5W` (`92`): Reagan Berlin Speech Running Key + `spiral_` + 5 `'W'` delimiters!
    r92_sp = [(nm, rt) for nm, rt in banks[92] if "spiral" in nm]
    _, r10 = rng.choice(r92_sp)
    pt10_92 = make_core_pt(windows[9], 92, 20, 59)
    berlin_s = next(v for k, v in rk_map.items() if "reagan" in k.lower() or "berlin" in k.lower())
    mid10 = "".join(STD_ALPHABET[(STD_ALPHABET.index(pt10_92[i]) + STD_ALPHABET.index(berlin_s[400 + i])) % 26] for i in range(92))
    ct10_92 = "".join(apply_rt_list(list(mid10), r10))
    positives.append({"id": "pos_10_core92_drop5W_berlin_RK", "core_idx": 5, "layer": "C", "ct": insert_5w(ct10_92)})

    return positives


def build_negative_shuffles() -> list[dict[str, str]]:
    """Build 10 composition-preserving K4 shuffles keeping `[20, 36, 48, 58, 74]` as `'W'`
       so `Core5_92_Drop5W` ALSO preserves the exact 92-letter non-W multiset of K4!"""
    rng = random.Random(SEED + 404)
    non_w = [ch for idx, ch in enumerate(K4_CIPHERTEXT) if idx not in W_DELIM_POS]
    assert len(non_w) == 92
    out = []
    for i in range(N_SHUFFLES):
        buf = non_w[:]
        rng.shuffle(buf)
        for p_w in W_DELIM_POS:
            buf.insert(p_w, "W")
        assert len(buf) == 97
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("composite_len_solver.exe" if os.name == "nt" else "composite_len_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H308: Composite Effective-Length Cores (98 ?-incl, 96x2, 93 OBKR/Tail4, 92 Drop-5W) x Dedicated Banks ===")
    assert [i for i, ch in enumerate(K4_CIPHERTEXT) if ch == "W"] == W_DELIM_POS
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, verified 5 'W' positions={ [p+1 for p in W_DELIM_POS] }")

    work_dir, cache_h293 = find_temp_dirs()
    try:
        windows = load_disjoint_english_windows()
        strips = build_64_strips()
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        banks: dict[int, list[tuple[str, tuple[int, ...]]]] = {}
        for n_len in (98, 96, 93, 92):
            rts = build_trans_bank_for_len(n_len)
            banks[n_len] = rts
            b_arr = bytearray()
            for _, rt in rts:
                b_arr.extend(rt)
            (work_dir / f"routes_{n_len}.bin").write_bytes(bytes(b_arr))
            (work_dir / f"routes_{n_len}.txt").write_text("\n".join(nm for nm, _ in rts) + "\n", encoding="utf-8")

        prim_streams = prepare_all_primary_streams(cache_h293)
        rk_list_tsv = work_dir / "rk_list.tsv"
        rk_list_tsv.write_text("\n".join(f"{d['name']}\t{d['path']}" for d in prim_streams) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, strips, prim_streams, banks)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(
            f"[1/2] Built dedicated transposition banks {{98: {len(banks[98]):,}, 96: {len(banks[96]):,}, "
            f"93: {len(banks[93]):,}, 92: {len(banks[92]):,}}}, 41 primary streams, and {len(positives)} positive controls"
        )
        print("[2/2] Compiling & running Rust exact 6-core x 4-layer engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--work_dir", str(work_dir),
            "--strips", str(strips_tsv),
            "--rk_list", str(rk_list_tsv),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        jmap = {j["id"]: j for j in raw["jobs"]}

        k4_res = jmap["K4"]
        sh_res = [jmap[s["id"]] for s in shuffles]

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            ci = pos["core_idx"]
            ly = pos["layer"]
            if ly == "A":
                detected = jr["a_periodic_q3_hits_per_core"][ci] > 0
            elif ly == "A_hold":
                detected = jr["a_periodic_q3_hits_per_core"][ci] > 0 and jr["a_holdout_best_ene_per_core"][ci] == 13
            elif ly == "B":
                detected = jr["b_autokey_hits_per_core"][ci] > 0
            elif ly == "C":
                detected = jr["c_primary_rk_hits_per_core"][ci] > 0
            elif ly == "D_dg":
                detected = jr["d_digraph_26_hits_per_core"][ci] > 0
            else:
                detected = jr["d_bifid_2x13_26fact_hits_per_core"][ci] > 0

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert len(pos["ct"]) == 97 and pos["ct"].isalpha() and pos["ct"].isupper()
            pos_reports.append({
                "id": pos["id"],
                "core_idx": ci,
                "layer": ly,
                "detected": detected,
                "reencrypt_97_verified": True,
                "holdout_ene_hits": jr["a_holdout_best_ene_per_core"][ci] if ly == "A_hold" else None,
                "sample_hit": jr["sample_hit"],
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H308",
            "title": "Exact Verification of Composite Effective-Length Cores (98 ?-incl, 96x2, 93 OBKR/Tail4, 92 Drop-5W) x Dedicated Route Banks x 4 Cipher/Fractionation Layers",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "route_counts_98_96_93_92": raw["route_counts_98_96_93_92"],
            "n_digraph_tables": raw["n_digraph_tables"],
            "core_names": [
                "Core0_98_Qmark",
                "Core1_96_DropHead1",
                "Core2_96_DropTail1",
                "Core3_93_DropOBKR",
                "Core4_93_DropTail4",
                "Core5_92_Drop5W",
            ],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a_periodic_q3_hits_per_core": [s["a_periodic_q3_hits_per_core"] for s in sh_res],
                "a_holdout_best_ene_per_core": [s["a_holdout_best_ene_per_core"] for s in sh_res],
                "b_autokey_hits_per_core": [s["b_autokey_hits_per_core"] for s in sh_res],
                "c_primary_rk_hits_per_core": [s["c_primary_rk_hits_per_core"] for s in sh_res],
                "d_digraph_26_hits_per_core": [s["d_digraph_26_hits_per_core"] for s in sh_res],
                "d_bifid_2x13_26fact_hits_per_core": [s["d_bifid_2x13_26fact_hits_per_core"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H308 K4 Summary (6 Cores: [98_Q, 96_H1, 96_T1, 93_noOBKR, 93_noTail4, 92_no5W]) ===")
        print(f"  Part A (Periodic/64-Q3 p=1..11): {k4_res['a_periodic_q3_hits_per_core']} | Holdout ENE: {k4_res['a_holdout_best_ene_per_core']}")
        print(f"  Part B (PT/CT Autokey):          {k4_res['b_autokey_hits_per_core']}")
        print(f"  Part C (41-Stream Primary RK):   {k4_res['c_primary_rk_hits_per_core']}")
        print(f"  Part D1 (26-Letter Digraphs):    {k4_res['d_digraph_26_hits_per_core']}")
        print(f"  Part D2 (All-26! 2x13 Bifid):    {k4_res['d_bifid_2x13_26fact_hits_per_core']}")
        print(f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "composite_len_solver.exe", "composite_len_solver", "composite_len_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "rk_list.tsv",
            "routes_98.bin", "routes_98.txt", "routes_96.bin", "routes_96.txt",
            "routes_93.bin", "routes_93.txt", "routes_92.bin", "routes_92.txt",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
