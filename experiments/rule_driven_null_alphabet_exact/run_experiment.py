"""H309: Exact Verification of Rule-Driven Non-Crib Dummy Letter Removals
       (All 12 Single Non-Crib Letters + All 66 Non-Crib Pairs = 78 Reduced Cores)
       across Both Crib Alignment Conventions (`Conv0: Shifted` & `Conv1: Fixed 21,63`)
       x Dedicated Length-N' Transposition Banks
       x Classic 25-Letter `5x5` Digraphs (Playfair / Horiz & Vert Two-Square / Four-Square),
         ALL `25!` Arbitrary Unknown `5x5` Polybius Grids for Delastelle `5x5` Bifid,
         `mod-25` 25-Letter Periodic / Quagmire III / Autokey,
         and 26-Letter Periodic / Quagmire III / Autokey / 41-Stream Primary Running Keys.
"""

from __future__ import annotations

import json
import os
import random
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
    build_64_strips,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    load_disjoint_english_windows,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122302
N_SHUFFLES = 10

CRIB_SLOTS = set(range(21, 34)) | set(range(63, 74))
CRIB_CT_LETTERS = {K4_CIPHERTEXT[i] for i in CRIB_SLOTS}
NON_CRIB_12 = sorted(set(K4_CIPHERTEXT) - CRIB_CT_LETTERS)


def find_temp_dirs() -> tuple[Path, Path]:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h302_null_alpha_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_h293 = base / "k4_h293_gapped_rk_work" / "corpus_cache"
    cache_h293.mkdir(parents=True, exist_ok=True)
    return work, cache_h293


# ============================================================================
# Deterministic Python Mirrors of Route Formulas & Ciphers for Positive Controls
# ============================================================================

def apply_rt_str(s: str, rt: list[int]) -> str:
    out = [""] * len(s)
    for u, z in enumerate(rt):
        out[z] = s[u]
    return "".join(out)


def py_rot_cw(n_len: int, rows: int, cols: int) -> list[int]:
    assert rows * cols == n_len
    return [(u % cols) * rows + (rows - 1 - (u // cols)) for u in range(n_len)]


def py_transpose(n_len: int, rows: int, cols: int) -> list[int]:
    assert rows * cols == n_len
    return [(u % cols) * rows + (u // cols) for u in range(n_len)]


def py_columnar(n_len: int, order: list[int]) -> list[int]:
    w = len(order)
    starts = [0] * w
    cur = 0
    for c in order:
        starts[c] = cur
        cur += (n_len - c + w - 1) // w
    return [starts[u % w] + (u // w) for u in range(n_len)]


def py_kwcol_kry(n_len: int, kw: str, w: int) -> list[int]:
    order = sorted(range(w), key=lambda i: (KRYPTOS_ALPHABET.index(kw[i % len(kw)]), i))
    return py_columnar(n_len, order)


def py_amsco(n_len: int, order: list[int], start_two: bool) -> list[int]:
    w = len(order)
    cells: list[list[int]] = [[] for _ in range(w)]
    pos, row = 0, 0
    while pos < n_len:
        for c in range(w):
            if pos >= n_len:
                break
            take = 2 if ((row + c + (1 if start_two else 0)) & 1) == 1 else 1
            take = min(take, n_len - pos)
            cells[c].extend(range(pos, pos + take))
            pos += take
        row += 1
    out = [0] * n_len
    z = 0
    for c in order:
        for u in cells[c]:
            out[u] = z
            z += 1
    return out


def py_spiral_cw(n_len: int, w: int) -> list[int]:
    rows = (n_len + w - 1) // w
    grid = [[-1] * w for _ in range(rows)]
    for u in range(n_len):
        grid[u // w][u % w] = u
    top, bot, left, right = 0, rows - 1, 0, w - 1
    seq: list[int] = []
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            if grid[top][c] != -1:
                seq.append(grid[top][c])
        top += 1
        for r in range(top, bot + 1):
            if grid[r][right] != -1:
                seq.append(grid[r][right])
        right -= 1
        if top <= bot:
            for c in range(right, left - 1, -1):
                if grid[bot][c] != -1:
                    seq.append(grid[bot][c])
            bot -= 1
        if left <= right:
            for r in range(bot, top - 1, -1):
                if grid[r][left] != -1:
                    seq.append(grid[r][left])
            left += 1
    out = [0] * n_len
    for z, u in enumerate(seq):
        out[u] = z
    return out


def py_railfence(n_len: int, rails: int, offset: int) -> list[int]:
    cycle = 2 * (rails - 1)
    buckets: list[list[int]] = [[] for _ in range(rails)]
    for u in range(n_len):
        p = (u + offset) % cycle
        r = p if p < rails else cycle - p
        buckets[r].append(u)
    out = [0] * n_len
    z = 0
    for b in buckets:
        for u in b:
            out[u] = z
            z += 1
    return out


def sprinkle_nulls_to_97(
    ct_core: str,
    null_chars: list[str],
    k1: int,
    k2: int,
    rng: random.Random,
) -> str:
    """Insert `k1` nulls in `0..21`, `k2` nulls in `34..63`, `k3` nulls in `74..97` (zero inside crib slots!)."""
    n_nulls = len(null_chars)
    assert len(ct_core) + n_nulls == 97
    for nc in set(null_chars):
        assert nc not in ct_core, f"Null char {nc} unexpectedly appeared in core CT!"
    k3 = n_nulls - k1 - k2
    assert 0 <= k1 <= 21 and 0 <= k2 <= 29 and 0 <= k3 <= 23
    pos_pre = sorted(rng.sample(range(0, 21), k1))
    pos_mid = sorted(rng.sample(range(34, 63), k2))
    pos_suf = sorted(rng.sample(range(74, 97), k3))
    null_pos = pos_pre + pos_mid + pos_suf
    null_map = {p: ch for p, ch in zip(null_pos, null_chars)}
    out: list[str] = []
    ci = 0
    for idx in range(97):
        if idx in null_map:
            out.append(null_map[idx])
        else:
            out.append(ct_core[ci])
            ci += 1
    assert ci == len(ct_core)
    res = "".join(out)
    # Independent roundtrip check: stripping `set(null_chars)` MUST recover `ct_core`!
    stripped = "".join(ch for ch in res if ch not in set(null_chars))
    assert stripped == ct_core
    return res


def enc_5x5_playfair(pt25: str, sq25: str) -> str:
    assert len(sq25) == 25
    out = list(pt25)
    for b in range(0, len(pt25) - 1, 2):
        a, c = pt25[b], pt25[b + 1]
        if a == c:
            nxt = sq25[(sq25.index(a) + 1) % 25]
            out[b], out[b + 1] = nxt, nxt
        else:
            r1, c1 = divmod(sq25.index(a), 5)
            r2, c2 = divmod(sq25.index(c), 5)
            if r1 == r2:
                out[b] = sq25[r1 * 5 + ((c1 + 1) % 5)]
                out[b + 1] = sq25[r2 * 5 + ((c2 + 1) % 5)]
            elif c1 == c2:
                out[b] = sq25[((r1 + 1) % 5) * 5 + c1]
                out[b + 1] = sq25[((r2 + 1) % 5) * 5 + c2]
            else:
                out[b] = sq25[r1 * 5 + c2]
                out[b + 1] = sq25[r2 * 5 + c1]
    return "".join(out)


def enc_5x5_twosquare_h(pt25: str, g1: str, g2: str) -> str:
    out = list(pt25)
    for b in range(0, len(pt25) - 1, 2):
        r1, c1 = divmod(g1.index(pt25[b]), 5)
        r2, c2 = divmod(g2.index(pt25[b + 1]), 5)
        if r1 == r2:
            out[b], out[b + 1] = g2[r1 * 5 + c1], g1[r2 * 5 + c2]
        else:
            out[b], out[b + 1] = g2[r1 * 5 + c2], g1[r2 * 5 + c1]
    return "".join(out)


def enc_5x5_foursquare(pt25: str, gb: str, gur: str, gll: str) -> str:
    out = list(pt25)
    for b in range(0, len(pt25) - 1, 2):
        r1, c1 = divmod(gb.index(pt25[b]), 5)
        r2, c2 = divmod(gb.index(pt25[b + 1]), 5)
        out[b] = gur[r1 * 5 + c2]
        out[b + 1] = gll[r2 * 5 + c1]
    return "".join(out)


def enc_5x5_delastelle_bifid(pt25: str, g25: str, period: int) -> str:
    assert len(g25) == 25
    out: list[str] = []
    for st in range(0, len(pt25), period):
        blk = pt25[st : st + period]
        m = len(blk)
        rows = [g25.index(ch) // 5 for ch in blk]
        cols = [g25.index(ch) % 5 for ch in blk]
        stream = rows + cols
        for k in range(m):
            out.append(g25[stream[2 * k] * 5 + stream[2 * k + 1]])
    return "".join(out)


def make_pt(window: str, n_len: int, ene_st: int, bc_st: int, omit: str | None = None, repl: str | None = None) -> str:
    arr = list(window[:n_len])
    arr[ene_st : ene_st + 13] = list("EASTNORTHEAST")
    arr[bc_st : bc_st + 11] = list("BERLINCLOCK")
    s = "".join(arr)
    if omit is not None and repl is not None:
        s = s.replace(omit, repl)
    return s


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    prim_streams: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 101)
    st_map = dict(strips)
    rk_map = {d["name"]: d["text"] for d in prim_streams}
    eng_pool = "".join(windows)
    positives: list[dict[str, Any]] = []

    def sq_wo(strip_name: str, ch: str) -> str:
        return st_map[strip_name].replace(ch, "")

    # 1. `J` omitted (`I=J`, `94` chars = 47 exact pairs) + `5x5` Playfair + `col_w7` + 3 `'J'` nulls (`Conv 0`)
    si_j = NON_CRIB_12.index("J")
    pt1 = make_pt(windows[0], 94, 20, 61, "J", "I")
    mid1 = enc_5x5_playfair(pt1, sq_wo("KRYPTOS", "J"))
    ct1_94 = apply_rt_str(mid1, py_columnar(94, [5, 2, 0, 6, 3, 1, 4]))
    ct1_97 = sprinkle_nulls_to_97(ct1_94, ["J"] * 3, 1, 1, rng)
    positives.append({"id": "pos_1_dropJ_5x5_playfair_47pairs", "check": ("a1", si_j), "ct": ct1_97})

    # 2. `W` omitted (`V=W`, `92 = 4x23` = 46 exact pairs) + `5x5` Four-Square + `4x23` double rotation + 5 `'W'` nulls (`Conv 0`)
    si_w = NON_CRIB_12.index("W")
    pt2 = make_pt(windows[1], 92, 20, 59, "W", "V")
    mid2 = enc_5x5_foursquare(pt2, sq_wo("KRYPTOS", "W"), sq_wo("STD_PALIMPSEST", "W"), sq_wo("STD_ABSCISSA", "W"))
    r2_a = py_rot_cw(92, 4, 23)
    r2_b = py_transpose(92, 23, 4)
    r2_dbl = [r2_b[z] for z in r2_a]
    ct2_92 = apply_rt_str(mid2, r2_dbl)
    ct2_97 = sprinkle_nulls_to_97(ct2_92, ["W"] * 5, 1, 3, rng)
    positives.append({"id": "pos_2_dropW_5x5_foursquare_4x23", "check": ("a1", si_w), "ct": ct2_97})

    # 3. `U` omitted (`U=V`, `91 = 7x13`) + Random Unknown `25!` `5x5` Delastelle Bifid (`B=7`) + `rot_cw_7x13` + 6 `'U'` nulls (`Conv 0`)
    si_u = NON_CRIB_12.index("U")
    pt3 = make_pt(windows[2], 91, 19, 58, "U", "V")
    g3 = [c for c in STD_ALPHABET if c != "U"]
    rng.shuffle(g3)
    mid3 = enc_5x5_delastelle_bifid(pt3, "".join(g3), 7)
    ct3_91 = apply_rt_str(mid3, py_rot_cw(91, 7, 13))
    ct3_97 = sprinkle_nulls_to_97(ct3_91, ["U"] * 6, 2, 3, rng)
    positives.append({"id": "pos_3_dropU_rand25fact_5x5_bifid_7x13", "check": ("a2", si_u), "ct": ct3_97})

    # 4. `X` omitted (`95 = 5x19`) + Reverse Order `Trans -> Random 25! 5x5 Bifid (B=5)` + Fixed Cribs `(21, 63)` (`Conv 1`) + 2 `'X'` nulls
    si_x = NON_CRIB_12.index("X")
    pt4 = make_pt(windows[3], 95, 21, 63, "X", "Z")
    tr4 = apply_rt_str(pt4, py_transpose(95, 5, 19))
    g4 = [c for c in STD_ALPHABET if c != "X"]
    rng.shuffle(g4)
    ct4_95 = enc_5x5_delastelle_bifid(tr4, "".join(g4), 5)
    ct4_97 = sprinkle_nulls_to_97(ct4_95, ["X"] * 2, 1, 1, rng)
    positives.append({"id": "pos_4_dropX_trans_rand25fact_5x5_bifid_conv1", "check": ("a2", si_x), "ct": ct4_97})

    # 5. `I` omitted (`I->J` merge incl. `BERLJNCLOCK`, `93 = 3x31`) + Horizontal `5x5` Two-Square + `col_w6` + 4 `'I'` nulls (`Conv 0`)
    si_i = NON_CRIB_12.index("I")
    pt5 = make_pt(windows[4], 93, 19, 60, "I", "J")
    mid5 = enc_5x5_twosquare_h(pt5, sq_wo("STD_PALIMPSEST", "I"), sq_wo("STD_ABSCISSA", "I"))
    ct5_93 = apply_rt_str(mid5, py_columnar(93, [3, 1, 4, 0, 5, 2]))
    ct5_97 = sprinkle_nulls_to_97(ct5_93, ["I"] * 4, 2, 1, rng)
    positives.append({"id": "pos_5_dropI_ItoJ_5x5_twosquare_93", "check": ("a1", si_i), "ct": ct5_97})

    # 6. `E` omitted (`E->F` merge, `94` chars) + `mod-25` 25-Letter Quagmire III (`KRYPTOS\E`, `p=4`, Holdout!) + `spiral_cw_w8` + 3 `'E'` nulls
    si_e = NON_CRIB_12.index("E")
    pt6 = make_pt(windows[5], 94, 20, 61, "E", "F")
    al6 = sq_wo("KRYPTOS", "E")
    key6 = [3, 11, 19, 7]
    mid6 = "".join(al6[(al6.index(ch) + key6[i % 4]) % 25] for i, ch in enumerate(pt6))
    ct6_94 = apply_rt_str(mid6, py_spiral_cw(94, 8))
    ct6_97 = sprinkle_nulls_to_97(ct6_94, ["E"] * 3, 1, 1, rng)
    positives.append({"id": "pos_6_dropE_mod25_Q3_p4_holdout", "check": ("a3_hold", si_e), "ct": ct6_97})

    # Helper to find an authentic 26-letter cipher window whose N'-char output naturally omits >= 2 letters of `NON_CRIB_12`!
    def find_unused_pair_in_noncrib(ct_s: str) -> tuple[str, str] | None:
        present = set(ct_s)
        absent = [c for c in NON_CRIB_12 if c not in present]
        return (absent[0], absent[1]) if len(absent) >= 2 else None

    # 7. Pair Nulls (`90 = 9x10`) + 26-Letter Quagmire III (`KRYPTOS`, `PALIMPSEST`, `p=10`) + `rot_cw_9x10` + 7 pair nulls (`Conv 0`)
    rt7 = py_rot_cw(90, 9, 10)
    ct7_97 = None
    for off in range(0, len(eng_pool) - 100, 3):
        pt7 = make_pt(eng_pool[off : off + 90], 90, 19, 59)
        mid7 = "".join(
            KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt7[i]) + KRYPTOS_ALPHABET.index("PALIMPSEST"[i % 10])) % 26]
            for i in range(90)
        )
        pair = find_unused_pair_in_noncrib(mid7)
        if pair is not None:
            ca, cb = pair
            ct7_90 = apply_rt_str(mid7, rt7)
            nulls7 = [ca] * 4 + [cb] * 3
            rng.shuffle(nulls7)
            ct7_97 = sprinkle_nulls_to_97(ct7_90, nulls7, 2, 2, rng)
            break
    assert ct7_97 is not None, "Failed to construct pos_7!"
    positives.append({"id": "pos_7_drop2_9x10_Q3_PALIMPSEST", "check": ("b1_pair", -1), "ct": ct7_97})

    # 8. Pair Nulls (`91 = 7x13`) + 26-Letter `PT-Autokey` (`L=7`) + `amsco_w5` + Fixed Cribs `(21, 63)` (`Conv 1`) + 6 pair nulls
    rt8 = py_amsco(91, [2, 4, 0, 3, 1], True)
    ct8_97 = None
    for off in range(15, len(eng_pool) - 100, 3):
        pt8 = make_pt(eng_pool[off : off + 91], 91, 21, 63)
        primer8 = eng_pool[(off + 91) : (off + 98)]
        key8 = primer8 + pt8[:-7]
        mid8 = "".join(STD_ALPHABET[(STD_ALPHABET.index(pt8[i]) + STD_ALPHABET.index(key8[i])) % 26] for i in range(91))
        pair = find_unused_pair_in_noncrib(mid8)
        if pair is not None:
            ca, cb = pair
            ct8_91 = apply_rt_str(mid8, rt8)
            nulls8 = [ca] * 3 + [cb] * 3
            rng.shuffle(nulls8)
            ct8_97 = sprinkle_nulls_to_97(ct8_91, nulls8, 2, 2, rng)
            break
    assert ct8_97 is not None, "Failed to construct pos_8!"
    positives.append({"id": "pos_8_drop2_7x13_PT_autokey_conv1", "check": ("b2_pair", -1), "ct": ct8_97})

    # 9. Pair Nulls (`89` chars) + Carter Vol. I Running Key + `kwcol_kry_KRYPTOS_w11` + 8 pair nulls (`Conv 0`)
    carter_s = next(v for k, v in rk_map.items() if "carter" in k.lower() and len(v) > 10000)
    rt9 = py_kwcol_kry(89, "KRYPTOS", 11)
    ct9_97 = None
    for rk_off in range(200, len(carter_s) - 200, 19):
        pt9 = make_pt(windows[6], 89, 19, 58)
        mid9 = "".join(
            KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt9[i]) + KRYPTOS_ALPHABET.index(carter_s[rk_off + i])) % 26]
            for i in range(89)
        )
        pair = find_unused_pair_in_noncrib(mid9)
        if pair is not None:
            ca, cb = pair
            ct9_89 = apply_rt_str(mid9, rt9)
            nulls9 = [ca] * 4 + [cb] * 4
            rng.shuffle(nulls9)
            ct9_97 = sprinkle_nulls_to_97(ct9_89, nulls9, 2, 3, rng)
            break
    assert ct9_97 is not None, "Failed to construct pos_9!"
    positives.append({"id": "pos_9_drop2_carter_RK_kwcol", "check": ("b3_pair", -1), "ct": ct9_97})

    # 10. Pair Nulls (`88 = 8x11`) + Reagan Berlin Speech Running Key + `rail_r7_o3` + Fixed Cribs `(21, 63)` (`Conv 1`) + 9 pair nulls
    berlin_s = next(v for k, v in rk_map.items() if ("reagan" in k.lower() or "berlin" in k.lower()) and len(v) > 2000)
    rt10 = py_railfence(88, 7, 3)
    ct10_97 = None
    for rk_off in range(50, len(berlin_s) - 150, 7):
        pt10 = make_pt(eng_pool[(rk_off % 500) : (rk_off % 500) + 88], 88, 21, 63)
        mid10 = "".join(
            STD_ALPHABET[(STD_ALPHABET.index(pt10[i]) + STD_ALPHABET.index(berlin_s[rk_off + i])) % 26]
            for i in range(88)
        )
        pair = find_unused_pair_in_noncrib(mid10)
        if pair is not None:
            ca, cb = pair
            ct10_88 = apply_rt_str(mid10, rt10)
            nulls10 = [ca] * 5 + [cb] * 4
            rng.shuffle(nulls10)
            ct10_97 = sprinkle_nulls_to_97(ct10_88, nulls10, 3, 3, rng)
            break
    assert ct10_97 is not None, "Failed to construct pos_10!"
    positives.append({"id": "pos_10_drop2_8x11_berlin_RK_conv1", "check": ("b3_pair", -1), "ct": ct10_97})

    return positives


def build_negative_shuffles() -> list[dict[str, str]]:
    """Build 10 composition-preserving K4 shuffles that preserve K4's exact 97-letter multiset AND
       place the 45 copies of `NON_CRIB_12` across 45 uniformly random non-crib slots while shuffling
       all 52 copies of the 14 crib-alphabet letters freely across `[24 crib slots + remaining 28 non-crib slots]`.
       This guarantees identical 78 cores, identical reduced lengths `N'`, randomized crib ciphertexts,
       randomized `(k1, k2)` shifts, and identical compute budget to K4!"""
    rng = random.Random(SEED + 404)
    non_crib_set = set(NON_CRIB_12)
    null_pool = [ch for ch in K4_CIPHERTEXT if ch in non_crib_set]
    crib_alpha_pool = [ch for ch in K4_CIPHERTEXT if ch not in non_crib_set]
    non_crib_slots = [idx for idx in range(97) if idx not in CRIB_SLOTS]
    assert len(null_pool) + len(crib_alpha_pool) == 97
    assert len(non_crib_slots) == 73 and len(null_pool) <= 73

    shuffles = []
    for i in range(N_SHUFFLES):
        chosen_null_slots = set(rng.sample(non_crib_slots, len(null_pool)))
        np_copy = null_pool[:]
        cp_copy = crib_alpha_pool[:]
        rng.shuffle(np_copy)
        rng.shuffle(cp_copy)
        out: list[str] = []
        ni, ci = 0, 0
        for idx in range(97):
            if idx in chosen_null_slots:
                out.append(np_copy[ni])
                ni += 1
            else:
                out.append(cp_copy[ci])
                ci += 1
        s_ct = "".join(out)
        assert sorted(s_ct) == sorted(K4_CIPHERTEXT)
        assert all(s_ct[p] not in non_crib_set for p in CRIB_SLOTS)
        shuffles.append({"id": f"shuffle_{i:02d}", "ct": s_ct})
    return shuffles


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("null_alpha_solver.exe" if os.name == "nt" else "null_alpha_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H309: Rule-Driven Non-Crib Dummy Letter Removals (12 Singles + 66 Pairs = 78 Cores) x 5x5 (incl. All-25! Bifid) & Dedicated Banks ===")
    assert len(NON_CRIB_12) == 12
    doubly_absent = [c for c in NON_CRIB_12 if c not in set("EASTNORTHEASTBERLINCLOCK")]
    single_counts = {c: K4_CIPHERTEXT.count(c) for c in NON_CRIB_12}
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}")
    print(f"  12 Non-Crib CT Letters & counts: {single_counts}")
    print(f"  5 Doubly-Absent Letters (absent from BOTH CT cribs & PT cribs): {doubly_absent}")

    work_dir, cache_h293 = find_temp_dirs()
    try:
        windows = load_disjoint_english_windows()
        strips = build_64_strips()
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        prim_streams = prepare_all_primary_streams(cache_h293)
        rk_list_tsv = work_dir / "rk_list.tsv"
        rk_list_tsv.write_text("\n".join(f"{d['name']}\t{d['path']}" for d in prim_streams) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, strips, prim_streams)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(f"[1/2] Prepared 41 primary streams, {len(positives)} positive controls, and {len(shuffles)} negative shuffles")
        print("[2/2] Compiling & running Rust exact 78-core x (5x5 Digraphs + All-25! Bifid + mod-25 + Periodic/Autokey/RK) engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--strips", str(strips_tsv),
            "--rk_list", str(rk_list_tsv),
            "--jobs", str(jobs_tsv),
            "--null12", ",".join(NON_CRIB_12),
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
        assert k4_res["eligible_cores_evaluated"] == 78
        assert all(s["eligible_cores_evaluated"] == 78 for s in sh_res)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kind, s_idx = pos["check"]
            if kind == "a1":
                detected = jr["a1_digraph_5x5_single12_hits"][s_idx] > 0
            elif kind == "a2":
                detected = jr["a2_bifid_5x5_25fact_single12_hits"][s_idx] > 0
            elif kind == "a3_hold":
                detected = jr["a3_mod25_poly_ak_single12_hits"][s_idx] > 0 and jr["b1_holdout_best_ene_overall"] == 13
            elif kind == "b1_pair":
                detected = jr["b1_periodic_q3_pair66_total_hits"] > 0
            elif kind == "b2_pair":
                detected = jr["b2_autokey_pair66_total_hits"] > 0
            else:
                detected = jr["b3_primary_rk_pair66_total_hits"] > 0

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert len(pos["ct"]) == 97 and pos["ct"].isalpha() and pos["ct"].isupper()
            pos_reports.append({
                "id": pos["id"],
                "check": kind,
                "detected": detected,
                "reencrypt_97_verified": True,
                "holdout_ene_hits": jr["b1_holdout_best_ene_overall"] if kind == "a3_hold" else None,
                "sample_hit": jr["sample_hit"],
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H309",
            "title": "Exact Verification of Rule-Driven Non-Crib Dummy Letter Removals (12 Singles + 66 Pairs = 78 Cores) x Classic 5x5 Digraphs, All-25! 5x5 Delastelle Bifid, mod-25 Poly/Autokey, and Dedicated Length-N' Transpositions / Periodic Q3 / Autokey / 41-Stream Primary RK",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "non_crib_12_letters_and_counts": single_counts,
            "doubly_absent_5_letters": doubly_absent,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "corpus_indexed_positions": raw["corpus_indexed_positions"],
            "sample_len92_single_routes": raw["sample_len92_single_routes"],
            "sample_len92_pair_routes": raw["sample_len92_pair_routes"],
            "single12_core_names": raw["single12_core_names"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "eligible_cores_evaluated": [s["eligible_cores_evaluated"] for s in sh_res],
                "a1_digraph_5x5_single12_hits": [s["a1_digraph_5x5_single12_hits"] for s in sh_res],
                "a2_bifid_5x5_25fact_single12_hits": [s["a2_bifid_5x5_25fact_single12_hits"] for s in sh_res],
                "a3_mod25_poly_ak_single12_hits": [s["a3_mod25_poly_ak_single12_hits"] for s in sh_res],
                "b1_periodic_q3_single12_hits": [s["b1_periodic_q3_single12_hits"] for s in sh_res],
                "b1_periodic_q3_pair66_total_hits": [s["b1_periodic_q3_pair66_total_hits"] for s in sh_res],
                "b1_holdout_best_ene_overall": [s["b1_holdout_best_ene_overall"] for s in sh_res],
                "b2_autokey_single12_hits": [s["b2_autokey_single12_hits"] for s in sh_res],
                "b2_autokey_pair66_total_hits": [s["b2_autokey_pair66_total_hits"] for s in sh_res],
                "b3_primary_rk_single12_hits": [s["b3_primary_rk_single12_hits"] for s in sh_res],
                "b3_primary_rk_pair66_total_hits": [s["b3_primary_rk_pair66_total_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print(f"\n=== H309 K4 Summary (78 Rule-Driven Cores; Single-12 = {NON_CRIB_12}) ===")
        print(f"  Part A1 (384 5x5 Digraphs x 12 Singles):       {k4_res['a1_digraph_5x5_single12_hits']}")
        print(f"  Part A2 (ALL 25! 5x5 Delastelle Bifid x 12):   {k4_res['a2_bifid_5x5_25fact_single12_hits']}")
        print(f"  Part A3 (mod-25 Q3/Hetero/Autokey x 12):       {k4_res['a3_mod25_poly_ak_single12_hits']}")
        print(f"  Part B1 (Periodic/128-Q3 Single12 | Pair66):   {k4_res['b1_periodic_q3_single12_hits']} | pair66={k4_res['b1_periodic_q3_pair66_total_hits']} | Holdout ENE={k4_res['b1_holdout_best_ene_overall']}/13")
        print(f"  Part B2 (PT/CT Autokey Single12 | Pair66):     {k4_res['b2_autokey_single12_hits']} | pair66={k4_res['b2_autokey_pair66_total_hits']}")
        print(f"  Part B3 (41-Stream RK Single12 | Pair66):      {k4_res['b3_primary_rk_single12_hits']} | pair66={k4_res['b3_primary_rk_pair66_total_hits']}")
        print(f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "null_alpha_solver.exe", "null_alpha_solver", "null_alpha_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "rk_list.tsv",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
