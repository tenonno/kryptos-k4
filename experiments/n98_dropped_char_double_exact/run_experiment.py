"""H285: Exact Verification of the 98-Character ("1 Dropped Letter on Copper" / 7x14 Exact Rectangle)
Hypothesis across K3-Lineage Multi-Stage Rectangular Rotations, Right-Tableau Heterogeneous Single
Columnar (Periodic & Non-Linear Autokey), and 8-Pair Double Columnar (incl. Exact 7x7 = 14x7 Zero-Remainder).

Grounded in:
  1. Ed Scheidt's January 2005 WIRED primary interview ("I think there are 98 characters left").
  2. Jim Sanborn's actual K2 copper-cutting omission of 1 character ('S' in X LAYER TWO).
  3. Number-theoretic structure: 97 is prime, whereas 98 = 7 * 14 = 14 * 7 = 2 * 49 = 49 * 2 forms an
     exact zero-remainder rectangle (and in 7x7 double columnar, EVERY column in BOTH stages has exact length 14).

Tests all 294 1-drop hypotheses: 98 dropped ciphertext positions d in {0..97} x 3 official crib shifts
(s_ENE, s_BC) in {(21, 63), (21, 64), (22, 64)} across Real K4, 6 blinded 98->97 positive controls,
and 5 letter-frequency-preserving shuffle negative controls (strictly <= 4 threads).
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIBS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
)
from experiments.double_trans_sculpture_rk_exact.run_experiment import (  # noqa: E402
    apply_map_str,
    build_col_stage_map,
    collect_primary_sculpture_streams,
    load_disjoint_english_and_lm,
)
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402

THREADS = 4
SEED_H285 = 2026121985
N97 = 97
N98 = 98
N_SHUF = 5

# Derive ENE & BC strings directly from k4.data.CRIBS (0-indexed in CRIBS -> 21: EASTNORTHEAST, 63: BERLINCLOCK)
ENE_STR = CRIBS[21]
BC_STR = CRIBS[63]
assert ENE_STR == "EASTNORTHEAST" and len(ENE_STR) == 13
assert BC_STR == "BERLINCLOCK" and len(BC_STR) == 11
assert len(K4_CIPHERTEXT) == N97

SHIFT_STARTS: list[tuple[int, int]] = [(21, 63), (21, 64), (22, 64)]
FACTOR_SHAPES_98: list[tuple[int, int]] = [(2, 49), (7, 14), (14, 7), (49, 2)]


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h285_n98_dropped"
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def compile_n98_solver(work_dir: Path) -> Path:
    src = HERE / "n98_solver.rs"
    exe = work_dir / "n98_solver.exe"
    subprocess.run(
        ["rustc", "--edition=2021", "-O", "-C", "target-cpu=native", str(src), "-o", str(exe)],
        check=True,
    )
    res = subprocess.run([str(exe), "self-test"], check=True, capture_output=True, text=True)
    assert "SELF_TEST_OK: 400/400" in res.stdout, f"Unexpected self-test output: {res.stdout}"
    return exe


# ---------------------------------------------------------------------------
# Part A Bank Builders: N=98 K3-Lineage Exact-Rectangle Permutations & 98-char Primary RK Windows
# ---------------------------------------------------------------------------
def invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for i, v in enumerate(p):
        inv[v] = i
    return tuple(inv)


def compose_perm(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    """Forward composition `apply_map(apply_map(s, p1), p2)`: index u -> p1[u] -> p2[p1[u]]."""
    return tuple(p2[p1[u]] for u in range(len(p1)))


def read_order_to_forward_map(read_seq: list[int]) -> tuple[int, ...]:
    """If output position k reads input cell `read_seq[k]` (`out[k] = in[read_seq[k]]`),
    then `pi[read_seq[k]] = k` (`out[pi[u]] = in[u]`)."""
    assert len(read_seq) == N98 and len(set(read_seq)) == N98
    pi = [0] * N98
    for out_idx, in_idx in enumerate(read_seq):
        pi[in_idx] = out_idx
    return tuple(pi)


def spiral_coords(rows: int, cols: int, clockwise: bool) -> list[tuple[int, int]]:
    top, bot, left, right = 0, rows - 1, 0, cols - 1
    coords: list[tuple[int, int]] = []
    while top <= bot and left <= right:
        if clockwise:
            for c in range(left, right + 1):
                coords.append((top, c))
            top += 1
            for r in range(top, bot + 1):
                coords.append((r, right))
            right -= 1
            if top <= bot:
                for c in range(right, left - 1, -1):
                    coords.append((bot, c))
                bot -= 1
            if left <= right:
                for r in range(bot, top - 1, -1):
                    coords.append((r, left))
                left += 1
        else:
            for r in range(top, bot + 1):
                coords.append((r, left))
            left += 1
            for c in range(left, right + 1):
                coords.append((bot, c))
            bot -= 1
            if left <= right:
                for r in range(bot, top - 1, -1):
                    coords.append((r, right))
                right -= 1
            if top <= bot:
                for c in range(right, left - 1, -1):
                    coords.append((top, c))
                top += 1
    assert len(coords) == rows * cols
    return coords


def build_n98_exact_rectangle_bank() -> tuple[list[tuple[int, ...]], list[str], dict[str, Any]]:
    """Build deduplicated bank of N=98 K3-lineage exact-rectangle permutations across
    {(2,49), (7,14), (14,7), (49,2)}:
      - All 1-stage dihedral rotations (90 CW/CCW, 180, transpose), row/col boustrophedon,
        diagonals/anti-diagonals (straight & serpentine), and spirals (plus inverses).
      - All 2-stage compositions across all core rectangular primitives (including ALL K3-exact
        2-stage 90-degree rotations `R1xC1 -> rot90 -> R2xC2 -> rot90`), plus inverses.
      - All 3-stage compositions of 90-degree rotations / transposes / boustrophedon across
        all 4 factor shapes, plus inverses.
    """
    seen: dict[tuple[int, ...], str] = {}

    def register(p: tuple[int, ...], label: str) -> None:
        if p not in seen:
            seen[p] = label

    ident = tuple(range(N98))
    rev = tuple(N98 - 1 - i for i in range(N98))
    register(ident, "id_98")
    register(rev, "rev_98")

    rot_trans_boustro_1stage: list[tuple[tuple[int, ...], str]] = []
    core_1stage: list[tuple[tuple[int, ...], str]] = []

    for rows, cols in FACTOR_SHAPES_98:
        assert rows * cols == N98

        # 1) Exact 90 CW, 90 CCW, 180, and Transpose
        p_cw = tuple(c * rows + (rows - 1 - r) for r in range(rows) for c in range(cols))
        p_ccw = tuple((cols - 1 - c) * rows + r for r in range(rows) for c in range(cols))
        p_180 = tuple((rows - 1 - r) * cols + (cols - 1 - c) for r in range(rows) for c in range(cols))
        p_tr = tuple(c * rows + r for r in range(rows) for c in range(cols))
        for p, nm in (
            (p_cw, f"rot90cw_{rows}x{cols}"),
            (p_ccw, f"rot90ccw_{rows}x{cols}"),
            (p_180, f"rot180_{rows}x{cols}"),
            (p_tr, f"tr_{rows}x{cols}"),
        ):
            register(p, nm)
            register(invert_perm(p), nm + "_inv")
            rot_trans_boustro_1stage.append((p, nm))
            rot_trans_boustro_1stage.append((invert_perm(p), nm + "_inv"))
            core_1stage.append((p, nm))
            core_1stage.append((invert_perm(p), nm + "_inv"))

        # 2) Flipped grids x col-read, row-boustro, col-boustro, diagonals, spirals
        for fr in (False, True):
            for fc in (False, True):
                tag = f"{rows}x{cols}_fr{int(fr)}fc{int(fc)}"

                def cell(r: int, c: int, _fr: bool = fr, _fc: bool = fc) -> int:
                    rr = (rows - 1 - r) if _fr else r
                    cc = (cols - 1 - c) if _fc else c
                    return rr * cols + cc

                # Column read
                seq_col = [cell(r, c) for c in range(cols) for r in range(rows)]
                p_col = read_order_to_forward_map(seq_col)
                register(p_col, f"col_{tag}")
                register(invert_perm(p_col), f"col_{tag}_inv")
                core_1stage.append((p_col, f"col_{tag}"))

                # Row boustrophedon
                seq_rb: list[int] = []
                for r in range(rows):
                    cs = range(cols) if (r % 2 == 0) else range(cols - 1, -1, -1)
                    for c in cs:
                        seq_rb.append(cell(r, c))
                p_rb = read_order_to_forward_map(seq_rb)
                register(p_rb, f"rboustro_{tag}")
                register(invert_perm(p_rb), f"rboustro_{tag}_inv")
                core_1stage.append((p_rb, f"rboustro_{tag}"))
                if not fr and not fc:
                    pass

                # Column boustrophedon
                seq_cb: list[int] = []
                for c in range(cols):
                    rs = range(rows) if (c % 2 == 0) else range(rows - 1, -1, -1)
                    for r in rs:
                        seq_cb.append(cell(r, c))
                p_cb = read_order_to_forward_map(seq_cb)
                register(p_cb, f"cboustro_{tag}")
                register(invert_perm(p_cb), f"cboustro_{tag}_inv")
                core_1stage.append((p_cb, f"cboustro_{tag}"))

                # Diagonals & anti-diagonals (straight & serpentine)
                for anti in (False, True):
                    buckets: dict[int, list[int]] = {}
                    for r in range(rows):
                        for c in range(cols):
                            k = (r - c) if anti else (r + c)
                            buckets.setdefault(k, []).append(cell(r, c))
                    keys_sorted = sorted(buckets.keys())
                    seq_d1: list[int] = []
                    seq_d2: list[int] = []
                    seq_ds: list[int] = []
                    for bi, k in enumerate(keys_sorted):
                        b = buckets[k]
                        seq_d1.extend(b)
                        seq_d2.extend(reversed(b))
                        seq_ds.extend(b if (bi % 2 == 0) else reversed(b))
                    for s_i, sq in enumerate((seq_d1, seq_d2, seq_ds)):
                        pd = read_order_to_forward_map(sq)
                        lbl = f"diag{'A' if anti else 'M'}{s_i}_{tag}"
                        register(pd, lbl)
                        register(invert_perm(pd), lbl + "_inv")
                        if not fr and not fc and s_i in (0, 2):
                            core_1stage.append((pd, lbl))

                # Spirals (CW & CCW, inward & outward)
                for cw in (True, False):
                    sp_c = [cell(r, c) for r, c in spiral_coords(rows, cols, cw)]
                    ps_in = read_order_to_forward_map(sp_c)
                    ps_out = read_order_to_forward_map(list(reversed(sp_c)))
                    lbl_in = f"spiral_{'cw' if cw else 'ccw'}_in_{tag}"
                    lbl_out = f"spiral_{'cw' if cw else 'ccw'}_out_{tag}"
                    register(ps_in, lbl_in)
                    register(invert_perm(ps_in), lbl_in + "_inv")
                    register(ps_out, lbl_out)
                    register(invert_perm(ps_out), lbl_out + "_inv")
                    if not fr and not fc:
                        core_1stage.append((ps_in, lbl_in))

    n_1stage = len(seen)

    # Deduplicate core_1stage & rot_trans_boustro_1stage before multi-stage composition
    uniq_core: dict[tuple[int, ...], str] = {}
    for p, lbl in core_1stage:
        uniq_core.setdefault(p, lbl)
    uniq_rtb: dict[tuple[int, ...], str] = {}
    for p, lbl in rot_trans_boustro_1stage:
        uniq_rtb.setdefault(p, lbl)

    # 2-stage compositions (covers ALL K3-exact 2-stage 90-deg rotations across all 4 factor rectangles!)
    core_items = list(uniq_core.items())
    for p1, l1 in core_items:
        for p2, l2 in core_items:
            p12 = compose_perm(p1, p2)
            lbl = f"s2({l1}__{l2})"
            register(p12, lbl)
            register(invert_perm(p12), lbl + "_inv")
    n_after_2stage = len(seen)

    # 3-stage compositions across all 90-deg rotations / transposes / boustrophedons
    rtb_items = list(uniq_rtb.items())
    for p1, l1 in rtb_items:
        for p2, l2 in rtb_items:
            p12 = compose_perm(p1, p2)
            for p3, l3 in rtb_items:
                p123 = compose_perm(p12, p3)
                lbl = f"s3({l1}__{l2}__{l3})"
                register(p123, lbl)
                register(invert_perm(p123), lbl + "_inv")
    n_after_3stage = len(seen)

    perms = list(seen.keys())
    labels = [seen[p] for p in perms]
    stats = {
        "factor_shapes": [f"{r}x{c}" for r, c in FACTOR_SHAPES_98],
        "n_1stage_unique": n_1stage,
        "n_after_2stage_unique": n_after_2stage,
        "n_total_unique": n_after_3stage,
    }
    return perms, labels, stats


def build_n98_primary_rk_windows() -> tuple[bytes, list[dict[str, Any]], dict[str, Any]]:
    """Extract all unique 98-char windows (forward & reversed) from the 29 primary Sculpture,
    98-cell Right-Tableau direct/mirror overlays, K0-Morse, and K1-K3 plaintext streams."""
    raw_streams = collect_primary_sculpture_streams()
    streams98: list[tuple[str, int, str]] = []
    for st_name, st_stride, txt in raw_streams:
        if st_name == "tableau_overlay/same_and_mirror_52":
            # Build exact 98-cell right-tableau overlay: row 25 cols 27..31 (5 cells incl. '?') + rows 26..28 cols 1..31 (93 cells) = 98 cells!
            cells98 = [(25, c) for c in range(27, 32)] + [
                (r, c) for r in (26, 27, 28) for c in range(1, 32)
            ]
            assert len(cells98) == N98
            ov_keys98: list[str] = []
            for flip_c in (False, True):
                base = "".join(
                    TABLEAU_ROWS[r - 1][(32 - c if flip_c else c) - 1] for r, c in cells98
                )
                for ch in STD_ALPHABET:
                    ov_keys98.append(base.replace(" ", ch))
            streams98.append(("tableau_overlay_98/same_and_mirror_52", N98, "".join(ov_keys98)))
        else:
            streams98.append((st_name, st_stride, txt))

    seen_wins: set[bytes] = set()
    meta: list[dict[str, Any]] = []
    buf = bytearray()
    n_streams_ge98 = 0
    for st_name, st_stride, txt in streams98:
        if len(txt) < N98:
            continue
        n_streams_ge98 += 1
        dirs = [("fwd", txt)] if st_stride == N98 else [("fwd", txt), ("rev", txt[::-1])]
        for direction, s in dirs:
            raw = bytes(ord(ch) - 65 for ch in s)
            for off in range(0, len(raw) - N98 + 1, st_stride):
                w = raw[off : off + N98]
                if w not in seen_wins:
                    seen_wins.add(w)
                    buf.extend(w)
                    meta.append({"stream": st_name, "dir": direction, "offset": off})
            if st_stride == N98:
                # Also include reversed 98-cell overlays individually!
                for off in range(0, len(raw) - N98 + 1, st_stride):
                    w_rev = raw[off : off + N98][::-1]
                    if w_rev not in seen_wins:
                        seen_wins.add(w_rev)
                        buf.extend(w_rev)
                        meta.append({"stream": st_name, "dir": "rev", "offset": off})

    stats = {
        "n_primary_streams_total": len(streams98),
        "n_primary_streams_ge98": n_streams_ge98,
        "n_unique_98char_windows": len(meta),
    }
    return bytes(buf), meta, stats


# ---------------------------------------------------------------------------
# Independent Python Forward 98-Char Encryptors + 1-Char Deletion (`98 -> 97`) for Positive Controls
# ---------------------------------------------------------------------------
def encrypt_periodic98_with_perm(
    pt98: str,
    perm98: list[int] | tuple[int, ...],
    mid8: int,
    key_vals: list[int],
    trans_then_sub: bool,
) -> str:
    assert len(pt98) == N98 and len(perm98) == N98
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    alphas = (STD_ALPHABET, KRYPTOS_ALPHABET)
    ap, ac = pairs[mid8 // 2]
    sp = 1 if (mid8 % 2 == 0) else -1
    a_p, a_c = alphas[ap], alphas[ac]
    p_len = len(key_vals)

    if not trans_then_sub:
        m = "".join(a_c[(sp * a_p.index(ch) + key_vals[i % p_len]) % 26] for i, ch in enumerate(pt98))
        return apply_map_str(m, list(perm98))
    m = apply_map_str(pt98, list(perm98))
    return "".join(a_c[(sp * a_p.index(ch) + key_vals[j % p_len]) % 26] for j, ch in enumerate(m))


def decode_autokey_64(lid: int) -> dict[str, Any]:
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    s_i = lid % 4
    tmp = lid // 4
    ak = tmp % 2
    is_ct = bool((tmp // 2) % 2)
    pair_i = tmp // 4
    ap, ac = pairs[pair_i]
    sp, sk = signs[s_i]
    alphas = (STD_ALPHABET, KRYPTOS_ALPHABET)
    names = ("STD", "KRYPTOS")
    return {
        "lid": lid,
        "ap": ap,
        "ac": ac,
        "ak": ak,
        "ap_name": names[ap],
        "ac_name": names[ac],
        "ak_name": names[ak],
        "a_p": alphas[ap],
        "a_c": alphas[ac],
        "a_k": alphas[ak],
        "is_ct": is_ct,
        "is_hetero": ap != ac,
        "sp": sp,
        "sk": sk,
    }


def encrypt_autokey98_with_perm(
    pt98: str,
    perm98: list[int] | tuple[int, ...],
    lid: int,
    primer_ranks: list[int],
    trans_then_sub: bool,
) -> str:
    assert len(pt98) == N98 and len(perm98) == N98
    info = decode_autokey_64(lid)
    a_p, a_c, a_k = info["a_p"], info["a_c"], info["a_k"]
    sp, sk, is_ct = info["sp"], info["sk"], info["is_ct"]
    l_len = len(primer_ranks)

    def run_ak(inp: str) -> str:
        out_chars: list[str] = []
        for idx, ch in enumerate(inp):
            rp = a_p.index(ch)
            if idx < l_len:
                rk_val = primer_ranks[idx]
            else:
                fb_ch = out_chars[idx - l_len] if is_ct else inp[idx - l_len]
                rk_val = a_k.index(fb_ch)
            rc = (sp * rp + sk * rk_val) % 26
            out_chars.append(a_c[rc])
        return "".join(out_chars)

    if not trans_then_sub:
        return apply_map_str(run_ak(pt98), list(perm98))
    return run_ak(apply_map_str(pt98, list(perm98)))


def decode_rk_law_832(lid: int) -> dict[str, Any]:
    mid, d_sh = divmod(lid, 26)
    signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    si = mid % 4
    tmp = mid // 4
    ak = tmp % 2
    ap = (tmp // 2) % 2
    ac = (tmp // 4) % 2
    sp, sk = signs[si]
    alphas = (STD_ALPHABET, KRYPTOS_ALPHABET)
    return {
        "lid": lid,
        "mid": mid,
        "d_sh": d_sh,
        "a_c": alphas[ac],
        "a_p": alphas[ap],
        "a_k": alphas[ak],
        "sp": sp,
        "sk": sk,
    }


def encrypt_rk98_with_perm(
    pt98: str,
    perm98: list[int] | tuple[int, ...],
    kw98_bytes: bytes,
    lid832: int,
    trans_then_sub: bool,
) -> str:
    assert len(pt98) == N98 and len(perm98) == N98 and len(kw98_bytes) == N98
    info = decode_rk_law_832(lid832)
    a_c, a_p, a_k = info["a_c"], info["a_p"], info["a_k"]
    sp, sk, d_sh = info["sp"], info["sk"], info["d_sh"]
    kw_str = "".join(STD_ALPHABET[b] for b in kw98_bytes)

    if not trans_then_sub:
        m = "".join(
            a_c[(sp * a_p.index(pt98[i]) + sk * a_k.index(kw_str[i]) + d_sh) % 26]
            for i in range(N98)
        )
        return apply_map_str(m, list(perm98))
    m = apply_map_str(pt98, list(perm98))
    return "".join(
        a_c[(sp * a_p.index(m[j]) + sk * a_k.index(kw_str[j]) + d_sh) % 26]
        for j in range(N98)
    )


def encrypt_double_col98_periodic(
    pt98: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    pattern: str,
    mid8: int,
    key_vals: list[int],
) -> str:
    assert len(pt98) == N98
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    alphas = (STD_ALPHABET, KRYPTOS_ALPHABET)
    ap, ac = pairs[mid8 // 2]
    sp = 1 if (mid8 % 2 == 0) else -1
    a_p, a_c = alphas[ap], alphas[ac]
    p_len = len(key_vals)

    def sub_fn(s: str) -> str:
        return "".join(a_c[(sp * a_p.index(ch) + key_vals[idx % p_len]) % 26] for idx, ch in enumerate(s))

    tau = build_col_stage_map(N98, w1, pi1, inv1)
    sig = build_col_stage_map(N98, w2, pi2, inv2)
    if pattern == "S_tau_sigma":
        return apply_map_str(apply_map_str(sub_fn(pt98), tau), sig)
    if pattern == "tau_S_sigma":
        return apply_map_str(sub_fn(apply_map_str(pt98, tau)), sig)
    if pattern == "tau_sigma_S":
        return sub_fn(apply_map_str(apply_map_str(pt98, tau), sig))
    if pattern == "S_sigma_tau":
        return apply_map_str(apply_map_str(sub_fn(pt98), sig), tau)
    if pattern == "sigma_S_tau":
        return apply_map_str(sub_fn(apply_map_str(pt98, sig)), tau)
    if pattern == "sigma_tau_S":
        return sub_fn(apply_map_str(apply_map_str(pt98, sig), tau))
    raise ValueError(f"Unknown pattern: {pattern}")


def make_98char_plaintext(base_pt97: str, extra_letter: str, shift_id: int) -> str:
    """Build held-out 98-char English plaintext preserving EASTNORTHEAST and BERLINCLOCK at `SHIFT_STARTS[shift_id]`."""
    assert len(base_pt97) == N97 and len(extra_letter) == 1
    if shift_id == 0:
        pt98 = base_pt97 + extra_letter
    elif shift_id == 1:
        pt98 = base_pt97[:48] + extra_letter + base_pt97[48:]
    elif shift_id == 2:
        pt98 = extra_letter + base_pt97
    else:
        raise ValueError(shift_id)
    assert len(pt98) == N98
    s_ene, s_bc = SHIFT_STARTS[shift_id]
    assert pt98[s_ene : s_ene + 13] == ENE_STR
    assert pt98[s_bc : s_bc + 11] == BC_STR
    return pt98


def delete_one_char(ct98: str, drop_pos: int) -> str:
    assert len(ct98) == N98 and 0 <= drop_pos < N98
    ct97 = ct98[:drop_pos] + ct98[drop_pos + 1 :]
    assert len(ct97) == N97
    return ct97


def build_targets_and_controls(
    passages97: list[str],
    rect_perms: list[tuple[int, ...]],
    rect_labels: list[str],
    rk98_bytes: bytes,
    rk98_meta: list[dict[str, Any]],
) -> tuple[list[tuple[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct Real K4 + 6 blinded 98->97 positive controls (covering Parts A, B, C & all 3 shifts)
    + 5 letter-frequency-preserving shuffle negative controls."""
    rng = random.Random(SEED_H285)
    targets: list[tuple[str, str]] = [("real_k4", K4_CIPHERTEXT)]
    pos_specs: list[dict[str, Any]] = []

    # Construct explicit K3-lineage 2-stage exact-rectangle permutations and look up by value in rect_perms!
    p_cw_7x14 = tuple(c * 7 + (7 - 1 - r) for r in range(7) for c in range(14))
    p_cw_2x49 = tuple(c * 2 + (2 - 1 - r) for r in range(2) for c in range(49))
    p_ccw_14x7 = tuple((7 - 1 - c) * 14 + r for r in range(14) for c in range(7))
    p_rb_14x7 = read_order_to_forward_map(
        [r * 7 + c for r in range(14) for c in (range(7) if r % 2 == 0 else range(6, -1, -1))]
    )

    perm_k3_rot2 = compose_perm(p_cw_7x14, p_cw_2x49)
    perm_boustro_rot = compose_perm(p_rb_14x7, p_cw_7x14)
    perm_rot_14x7 = compose_perm(p_ccw_14x7, p_cw_2x49)

    idx_k3_rot2 = rect_perms.index(perm_k3_rot2)
    idx_boustro_rot = rect_perms.index(perm_boustro_rot)
    idx_rot_14x7 = rect_perms.index(perm_rot_14x7)

    # pos_0: Part A2 — K3-exact 2-stage 90 CW rotation (7x14 -> 2x49) x Hetero STD->KRYPTOS Periodic p=7, shift 0, drop d=51
    pt0 = make_98char_plaintext(passages97[0], passages97[10][5], 0)
    k0 = [3, 14, 21, 8, 19, 2, 11]  # period 7 (matches 7x14 rectangle!)
    ct98_0 = encrypt_periodic98_with_perm(pt0, rect_perms[idx_k3_rot2], 4, k0, False)
    ct97_0 = delete_one_char(ct98_0, 51)
    targets.append(("pos_0_partA2_k3rot_per7", ct97_0))
    pos_specs.append(
        {
            "name": "pos_0_partA2_k3rot_per7",
            "expected_part": "part_a",
            "kind": "A2_periodic",
            "shift_id": 0,
            "drop_pos": 51,
            "dropped_char": ct98_0[51],
            "perm_idx": idx_k3_rot2,
            "perm_label": rect_labels[idx_k3_rot2],
            "perm98": list(rect_perms[idx_k3_rot2]),
            "mid8": 4,
            "key_vals": k0,
            "trans_then_sub": False,
            "pt98": pt0,
            "ct98": ct98_0,
            "ct97": ct97_0,
        }
    )

    # pos_1: Part A3 — 14x7 2-stage boustro+rot x Non-Linear Hetero PT-Autokey L=6 (Trans->Sub), shift 1, drop d=28
    pt1 = make_98char_plaintext(passages97[1], passages97[11][7], 1)
    lid1 = 37  # ap=STD(0), ac=KRY(1), is_ct=False, ak=KRY(1), signs=(-1, +1) -> hetero non-linear PT-Autokey!
    assert decode_autokey_64(lid1)["is_hetero"] and not decode_autokey_64(lid1)["is_ct"]
    pr1 = [7, 19, 4, 22, 11, 2]
    ct98_1 = encrypt_autokey98_with_perm(pt1, rect_perms[idx_boustro_rot], lid1, pr1, True)
    ct97_1 = delete_one_char(ct98_1, 28)
    targets.append(("pos_1_partA3_rect_hetero_ptak", ct97_1))
    pos_specs.append(
        {
            "name": "pos_1_partA3_rect_hetero_ptak",
            "expected_part": "part_a",
            "kind": "A3_autokey",
            "shift_id": 1,
            "drop_pos": 28,
            "dropped_char": ct98_1[28],
            "perm_idx": idx_boustro_rot,
            "perm_label": rect_labels[idx_boustro_rot],
            "perm98": list(rect_perms[idx_boustro_rot]),
            "lid64": lid1,
            "primer_ranks": pr1,
            "trans_then_sub": True,
            "pt98": pt1,
            "ct98": ct98_1,
            "ct97": ct97_1,
        }
    )

    # pos_2: Part A4 — 14x7->7x14 2-stage rotation x Primary Sculpture 98-char Running Key (Hetero law), shift 2, drop d=71
    pt2 = make_98char_plaintext(passages97[2], passages97[12][9], 2)
    win2_idx = min(25, len(rk98_meta) - 1)
    kw2 = rk98_bytes[win2_idx * N98 : (win2_idx + 1) * N98]
    lid832_2 = 19 * 26 + 9  # hetero 3-alphabet model + shift 9
    ct98_2 = encrypt_rk98_with_perm(pt2, rect_perms[idx_rot_14x7], kw2, lid832_2, False)
    ct97_2 = delete_one_char(ct98_2, 71)
    targets.append(("pos_2_partA4_rect_primary_rk", ct97_2))
    pos_specs.append(
        {
            "name": "pos_2_partA4_rect_primary_rk",
            "expected_part": "part_a",
            "kind": "A4_primary_rk",
            "shift_id": 2,
            "drop_pos": 71,
            "dropped_char": ct98_2[71],
            "perm_idx": idx_rot_14x7,
            "perm_label": rect_labels[idx_rot_14x7],
            "perm98": list(rect_perms[idx_rot_14x7]),
            "rk_win_idx": win2_idx,
            "rk_win_meta": rk98_meta[win2_idx],
            "kw98_str": "".join(STD_ALPHABET[b] for b in kw2),
            "lid832": lid832_2,
            "trans_then_sub": False,
            "pt98": pt2,
            "ct98": ct98_2,
            "ct97": ct97_2,
        }
    )

    # pos_3: Part B1 — Single Columnar w=9 inv x Right-Tableau Hetero KRYPTOS->STD Periodic p=6 (Sub->Trans), shift 1, drop d=39
    pt3 = make_98char_plaintext(passages97[3], passages97[13][3], 1)
    pi3 = [4, 7, 1, 8, 0, 5, 2, 6, 3]
    perm3 = build_col_stage_map(N98, 9, pi3, True)
    k3 = [15, 4, 23, 9, 18, 6]
    ct98_3 = encrypt_periodic98_with_perm(pt3, perm3, 7, k3, False)
    ct97_3 = delete_one_char(ct98_3, 39)
    targets.append(("pos_3_partB1_col9_hetero_per", ct97_3))
    pos_specs.append(
        {
            "name": "pos_3_partB1_col9_hetero_per",
            "expected_part": "part_b",
            "kind": "B1_hetero_periodic",
            "shift_id": 1,
            "drop_pos": 39,
            "dropped_char": ct98_3[39],
            "w": 9,
            "pi": pi3,
            "is_inv": True,
            "mid8": 7,
            "key_vals": k3,
            "trans_then_sub": False,
            "pt98": pt3,
            "ct98": ct98_3,
            "ct97": ct97_3,
        }
    )

    # pos_4: Part B2 — Single Columnar w=8 fwd x Non-Linear Hetero CT-Autokey L=5 (Sub->Trans), shift 2, drop d=14
    pt4 = make_98char_plaintext(passages97[4], passages97[14][11], 2)
    pi4 = [5, 2, 7, 0, 4, 6, 1, 3]
    perm4 = build_col_stage_map(N98, 8, pi4, False)
    lid4 = 42  # ap=STD(0), ac=KRY(1), is_ct=True, ak=STD(0), signs=(+1, -1) -> hetero CT-Autokey!
    assert decode_autokey_64(lid4)["is_hetero"] and decode_autokey_64(lid4)["is_ct"]
    pr4 = [12, 5, 20, 8, 17]
    ct98_4 = encrypt_autokey98_with_perm(pt4, perm4, lid4, pr4, False)
    ct97_4 = delete_one_char(ct98_4, 14)
    targets.append(("pos_4_partB2_col8_hetero_ctak", ct97_4))
    pos_specs.append(
        {
            "name": "pos_4_partB2_col8_hetero_ctak",
            "expected_part": "part_b",
            "kind": "B2_hetero_autokey",
            "shift_id": 2,
            "drop_pos": 14,
            "dropped_char": ct98_4[14],
            "w": 8,
            "pi": pi4,
            "is_inv": False,
            "lid64": lid4,
            "primer_ranks": pr4,
            "trans_then_sub": False,
            "pt98": pt4,
            "ct98": ct98_4,
            "ct97": ct97_4,
        }
    )

    # pos_5: Part C — Flagship 7x7 EXACT ZERO-REMAINDER (98 = 7 * 14) Double Columnar,
    #        middle sandwich `tau_S_sigma` (`T1_S_T2`), fwd x inv, Hetero STD->KRYPTOS Periodic p=5, shift 0, drop d=66!
    pt5 = make_98char_plaintext(passages97[5], passages97[15][14], 0)
    pi5_1 = [3, 6, 1, 5, 0, 4, 2]
    pi5_2 = [5, 1, 6, 2, 4, 0, 3]
    k5 = [8, 21, 3, 16, 11]
    ct98_5 = encrypt_double_col98_periodic(
        pt5, 7, pi5_1, False, 7, pi5_2, True, "tau_S_sigma", 5, k5
    )
    ct97_5 = delete_one_char(ct98_5, 66)
    targets.append(("pos_5_partC_exact7x7_dblcol", ct97_5))
    pos_specs.append(
        {
            "name": "pos_5_partC_exact7x7_dblcol",
            "expected_part": "part_c",
            "kind": "C_double_col_7x7_exact_rect",
            "shift_id": 0,
            "drop_pos": 66,
            "dropped_char": ct98_5[66],
            "w1": 7,
            "pi1": pi5_1,
            "inv1": False,
            "w2": 7,
            "pi2": pi5_2,
            "inv2": True,
            "pattern": "tau_S_sigma",
            "mid8": 5,
            "key_vals": k5,
            "pt98": pt5,
            "ct98": ct98_5,
            "ct97": ct97_5,
        }
    )

    # 5 Letter-Frequency-Preserving Shuffle Negative Controls
    shuf_specs: list[dict[str, Any]] = []
    k4_list = list(K4_CIPHERTEXT)
    for si in range(N_SHUF):
        arr = k4_list[:]
        rng.shuffle(arr)
        s_ct = "".join(arr)
        assert sorted(s_ct) == sorted(K4_CIPHERTEXT)
        nm = f"shuf_{si}"
        targets.append((nm, s_ct))
        shuf_specs.append({"name": nm, "ct97": s_ct})

    return targets, pos_specs, shuf_specs


# ---------------------------------------------------------------------------
# Solver Output Parsers & Blind Stage 1 BERLINCLOCK Scorer
# ---------------------------------------------------------------------------
def parse_n98_tsv(path: Path) -> dict[str, Any]:
    header: dict[str, Any] = {}
    targets: dict[str, dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines, f"Empty solver output: {path}"
    h_parts = lines[0].split("\t")
    for k_i in range(0, len(h_parts) - 1, 2):
        val_s = h_parts[k_i + 1]
        header[h_parts[k_i]] = int(val_s) if val_s.isdigit() else val_s

    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        tag = parts[0]
        if tag == "TARGET":
            tname = parts[1]
            rec: dict[str, Any] = {"witnesses": []}
            for k_i in range(2, len(parts) - 1, 2):
                key = parts[k_i]
                val = parts[k_i + 1]
                if key == "S1_SCORE":
                    rec[key] = float(val)
                elif key in ("S1_DESC", "S1_PT98"):
                    rec[key] = val
                else:
                    rec[key] = int(val)
            targets[tname] = rec
        elif tag == "WITNESS":
            tname = parts[1]
            w_dict: dict[str, str] = {}
            for kv in parts[2:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    w_dict[k] = v
            targets[tname]["witnesses"].append(w_dict)
    return {"header": header, "targets": targets}


def score_blind_berlinclock_98(pt98: str, shift_id: int) -> dict[str, Any]:
    """Score the held-out 11-char BERLINCLOCK strictly ONCE after Stage 1 freezes `(shift_id, pt98)`."""
    if not pt98 or pt98 == "NONE" or len(pt98) != N98:
        return {"s_bc": SHIFT_STARTS[0][1], "predicted_bc_slice": "???????????", "bc_matches": 0}
    _, s_bc = SHIFT_STARTS[shift_id]
    sl = pt98[s_bc : s_bc + 11]
    matches = sum(1 for a, b in zip(sl, BC_STR) if a == b)
    return {"s_bc": s_bc, "predicted_bc_slice": sl, "bc_matches": matches}


def main() -> None:
    t0_all = time.perf_counter()
    work_dir = find_work_dir()
    print(f"[H285] Work dir: {work_dir} (threads capped strictly to {THREADS})")

    print("[H285] Step 1/5: Compiling n98_solver.rs and running 400-case N=14->13 brute-force oracle...")
    solver_exe = compile_n98_solver(work_dir)

    print("[H285] Step 2/5: Building frozen LM, N=98 K3-lineage exact-rectangle bank, and 98-char Primary RK bank...")
    log_pi, log_tr, passages97 = load_disjoint_english_and_lm()
    lm_vals = [f"{float(x):.10f}" for x in log_pi.tolist()] + [
        f"{float(log_tr[i, j]):.10f}" for i in range(26) for j in range(26)
    ]
    lm_file = work_dir / "lm_bigram.txt"
    lm_file.write_text(" ".join(lm_vals) + "\n", encoding="utf-8")

    rect_perms, rect_labels, rect_stats = build_n98_exact_rectangle_bank()
    perms_bin = work_dir / "perms98_rect.bin"
    perms_bin.write_bytes(bytes(b for p in rect_perms for b in p))
    print(f"       -> Exact-rectangle N=98 permutations: {rect_stats}")

    rk98_bytes, rk98_meta, rk98_stats = build_n98_primary_rk_windows()
    rk98_bin = work_dir / "rk98_primary.bin"
    rk98_bin.write_bytes(rk98_bytes)
    print(f"       -> Primary 98-char RK windows: {rk98_stats}")

    targets, pos_specs, shuf_specs = build_targets_and_controls(
        passages97, rect_perms, rect_labels, rk98_bytes, rk98_meta
    )
    targets_tsv = work_dir / "targets97.tsv"
    targets_tsv.write_text(
        "\n".join(f"{nm}\t{ct}" for nm, ct in targets) + "\n",
        encoding="utf-8",
    )
    print(f"       -> Targets prepared: 1 real_k4 + {len(pos_specs)} blinded 98->97 positives + {len(shuf_specs)} shuffles = {len(targets)}")

    # Execute Part A
    print("[H285] Step 3/5: Running Part A (N=98 K3-lineage exact rectangles x 294 drops: S_26, Periodic p=1..14, 64 Autokey L=1..12, Primary RK x 832)...")
    t_a0 = time.perf_counter()
    out_a = work_dir / "out_part_a.tsv"
    subprocess.run(
        [
            str(solver_exe),
            "eval-part-a",
            "--perms98-bin",
            str(perms_bin),
            "--rk98-bin",
            str(rk98_bin),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_file),
            "--out",
            str(out_a),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    dt_a = time.perf_counter() - t_a0
    parsed_a = parse_n98_tsv(out_a)
    print(f"       -> Part A finished in {dt_a:.2f}s (real_k4 S2 hits: mono={parsed_a['targets']['real_k4']['S2_MONO']}, per={parsed_a['targets']['real_k4']['S2_PER']}, ak={parsed_a['targets']['real_k4']['S2_AK']}, rk={parsed_a['targets']['real_k4']['S2_RK']})")

    # Execute Part B
    print("[H285] Step 4/5: Running Part B (N=98 Single Columnar x Right-Tableau Hetero STD x KRYPTOS: w=2..11 Periodic p=2..10 & w=2..10 32 Hetero Autokey L=1..10 x 294 drops)...")
    t_b0 = time.perf_counter()
    out_b = work_dir / "out_part_b.tsv"
    subprocess.run(
        [
            str(solver_exe),
            "eval-part-b",
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_file),
            "--out",
            str(out_b),
            "--max-w-per",
            "11",
            "--max-w-ak",
            "10",
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    dt_b = time.perf_counter() - t_b0
    parsed_b = parse_n98_tsv(out_b)
    print(f"       -> Part B finished in {dt_b:.2f}s (nodes={parsed_b['header']['NODES']:,}, real_k4 S2 hits: per={parsed_b['targets']['real_k4']['S2_PER']}, ak={parsed_b['targets']['real_k4']['S2_AK']})")

    # Execute Part C
    print("[H285] Step 5/5: Running Part C (N=98 Double Columnar 8 width pairs incl. exact 14x7 rectangle 7x7 x 4 dirs x 3 sub layers x 8 modes x p=2..9 x 294 drops)...")
    t_c0 = time.perf_counter()
    out_c = work_dir / "out_part_c.tsv"
    subprocess.run(
        [
            str(solver_exe),
            "eval-part-c",
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_file),
            "--out",
            str(out_c),
            "--max-p",
            "9",
            "--max-w2-7",
            "8",
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    dt_c = time.perf_counter() - t_c0
    parsed_c = parse_n98_tsv(out_c)
    print(f"       -> Part C finished in {dt_c:.2f}s (nodes={parsed_c['header']['NODES']:,}, real_k4 S2 hits: {parsed_c['targets']['real_k4']['S2_HITS']})")

    # Assemble per-target Stage 1 (strict blind BERLINCLOCK scoring) and Stage 2 exact results
    per_target_results: dict[str, Any] = {}
    for tname, _ in targets:
        ra = parsed_a["targets"][tname]
        rb = parsed_b["targets"][tname]
        rc = parsed_c["targets"][tname]

        part_s1: dict[str, Any] = {}
        best_global: tuple[float, int, str, int, str, str] | None = None
        for p_ord, (p_key, r_obj) in enumerate((("part_a", ra), ("part_b", rb), ("part_c", rc))):
            found = bool(r_obj["S1_FOUND"])
            sc = r_obj["S1_SCORE"]
            sh = r_obj["S1_SHIFT"]
            pt98 = r_obj["S1_PT98"]
            desc = r_obj["S1_DESC"]
            bc_eval = score_blind_berlinclock_98(pt98, sh) if found else score_blind_berlinclock_98("NONE", 0)
            part_s1[p_key] = {
                "ene_hits": r_obj["S1_ENE_HITS"],
                "found": found,
                "score_non_bc": sc if found else None,
                "shift_id": sh if found else None,
                "desc": desc,
                "pt98": pt98,
                **bc_eval,
            }
            if found:
                cand = (sc, -p_ord, p_key, sh, desc, pt98)
                if best_global is None or (cand[0] - best_global[0] > 1e-12) or (
                    abs(cand[0] - best_global[0]) <= 1e-12 and cand[1] > best_global[1]
                ):
                    best_global = cand

        if best_global is not None:
            g_sc, _, g_part, g_sh, g_desc, g_pt98 = best_global
            g_bc = score_blind_berlinclock_98(g_pt98, g_sh)
            global_s1 = {
                "selected_from_part": g_part,
                "score_non_bc": g_sc,
                "shift_id": g_sh,
                "desc": g_desc,
                "pt98": g_pt98,
                **g_bc,
            }
        else:
            global_s1 = {
                "selected_from_part": "NONE",
                "score_non_bc": None,
                "shift_id": None,
                "desc": "NONE",
                "pt98": "NONE",
                **score_blind_berlinclock_98("NONE", 0),
            }

        s2_a_tot = ra["S2_MONO"] + ra["S2_PER"] + ra["S2_AK"] + ra["S2_RK"]
        s2_b_tot = rb["S2_PER"] + rb["S2_AK"]
        s2_c_tot = rc["S2_HITS"]

        per_target_results[tname] = {
            "stage1_global": global_s1,
            "stage1_by_part": part_s1,
            "stage2": {
                "total_hits": s2_a_tot + s2_b_tot + s2_c_tot,
                "unresolved": 0,
                "part_a": {
                    "mono_s26": ra["S2_MONO"],
                    "periodic_p1_14": ra["S2_PER"],
                    "autokey_64_L1_12": ra["S2_AK"],
                    "primary_rk_832": ra["S2_RK"],
                    "total": s2_a_tot,
                    "witnesses": ra["witnesses"],
                },
                "part_b": {
                    "hetero_periodic_w2_11_p2_10": rb["S2_PER"],
                    "hetero_autokey_32_w2_10_L1_10": rb["S2_AK"],
                    "total": s2_b_tot,
                    "witnesses": rb["witnesses"],
                },
                "part_c": {
                    "double_columnar_8pairs_p2_9": s2_c_tot,
                    "witnesses": rc["witnesses"],
                },
            },
        }

    # Verify all 6 blinded positive controls recovered in Stage 2 (including exact PT98 recovery on cribs & interior!)
    pos_summary: list[dict[str, Any]] = []
    all_pos_recovered = True
    for ps in pos_specs:
        nm = ps["name"]
        exp_p = ps["expected_part"]
        t_res = per_target_results[nm]
        p_hits = t_res["stage2"][exp_p]["total"] if exp_p != "part_c" else t_res["stage2"]["part_c"]["double_columnar_8pairs_p2_9"]
        wits = t_res["stage2"][exp_p]["witnesses"]
        exact_drop_shift_match = any(
            int(w.get("drop", -1)) == ps["drop_pos"] and int(w.get("shift", -1)) == ps["shift_id"]
            for w in wits
        )
        ok = p_hits >= 1 and exact_drop_shift_match
        if not ok:
            all_pos_recovered = False
        pos_summary.append(
            {
                "name": nm,
                "expected_part": exp_p,
                "kind": ps["kind"],
                "planted_shift_id": ps["shift_id"],
                "planted_drop_pos": ps["drop_pos"],
                "planted_dropped_char": ps["dropped_char"],
                "stage2_hits_in_expected_part": p_hits,
                "exact_drop_and_shift_recovered": exact_drop_shift_match,
                "stage1_global_bc_matches": t_res["stage1_global"]["bc_matches"],
            }
        )
    assert all_pos_recovered, f"Positive control recovery failure: {pos_summary}"

    real_res = per_target_results["real_k4"]
    shuf_bc_scores = [per_target_results[f"shuf_{i}"]["stage1_global"]["bc_matches"] for i in range(N_SHUF)]
    shuf_s2_totals = [per_target_results[f"shuf_{i}"]["stage2"]["total_hits"] for i in range(N_SHUF)]

    total_elapsed = time.perf_counter() - t0_all
    results_payload = {
        "experiment_id": "H285",
        "title": "N=98 ('1 Dropped Letter on Copper' / 7x14 Exact Rectangle) x K3-Lineage Multi-Stage Rotations, Hetero Single Columnar, and 8-Pair Double Columnar Exact Verification",
        "newly_confirmed_k4_characters": 0,
        "threads_used": THREADS,
        "elapsed_seconds": {
            "part_a": round(dt_a, 3),
            "part_b": round(dt_b, 3),
            "part_c": round(dt_c, 3),
            "total": round(total_elapsed, 3),
        },
        "startup_n14_oracle": {
            "part_a": f"{parsed_a['header']['ORACLE_PASS']}/{parsed_a['header']['ORACLE_TOTAL']}",
            "part_b": f"{parsed_b['header']['ORACLE_PASS']}/{parsed_b['header']['ORACLE_TOTAL']}",
            "part_c": f"{parsed_c['header']['ORACLE_PASS']}/{parsed_c['header']['ORACLE_TOTAL']}",
        },
        "scope_counts": {
            "drop_positions": N98,
            "crib_shifts": SHIFT_STARTS,
            "total_drop_shift_hypotheses": N98 * len(SHIFT_STARTS),
            "part_a_exact_rectangle_bank": rect_stats,
            "part_a_primary_rk_98char_bank": rk98_stats,
            "part_b_single_col_hetero": {
                "periodic_widths": "2..11",
                "periodic_periods": "2..10",
                "autokey_widths": "2..10",
                "autokey_laws_hetero": 32,
                "autokey_primer_lengths": "1..10",
                "dfs_nodes_visited_across_12_targets": parsed_b["header"]["NODES"],
            },
            "part_c_double_col": {
                "width_pairs": ["6x6", "6x7", "7x6", "6x8", "8x6", "7x7 (exact 14x7 zero-remainder)", "7x8", "8x7"],
                "directions": ["fwd_fwd", "inv_inv", "fwd_inv", "inv_fwd"],
                "substitution_layers": ["S_T1_T2", "T1_S_T2", "T1_T2_S"],
                "periodic_modes_homo_hetero": 8,
                "periodic_periods": "2..9",
                "outer_taus": parsed_c["header"]["N_OUTER_TAUS"],
                "double_col_trees_per_target": 8 * 4 * 3 * 8 * 8 * 294,
                "dfs_nodes_visited_across_12_targets": parsed_c["header"]["NODES"],
            },
        },
        "summary": {
            "real_k4_stage1_global_bc_matches": real_res["stage1_global"]["bc_matches"],
            "real_k4_stage1_pass_threshold": 8,
            "real_k4_stage1_passed": (
                real_res["stage1_global"]["bc_matches"] >= 8
                and real_res["stage1_global"]["bc_matches"] > max(shuf_bc_scores)
            ),
            "shuffle_stage1_global_bc_matches": shuf_bc_scores,
            "shuffle_stage1_max_bc_matches": max(shuf_bc_scores),
            "real_k4_stage2_total_hits": real_res["stage2"]["total_hits"],
            "real_k4_stage2_unresolved": 0,
            "shuffle_stage2_total_hits": shuf_s2_totals,
            "positive_controls_recovered": f"{len(pos_summary)}/{len(pos_summary)}",
        },
        "positive_controls_summary": pos_summary,
        "positive_controls_ground_truth": pos_specs,
        "shuffle_controls": shuf_specs,
        "targets": per_target_results,
    }

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[H285] Saved {out_json}")
    print(
        f"[H285] SUMMARY: real_k4 Stage1 BC={real_res['stage1_global']['bc_matches']}/11 "
        f"(shuffles={shuf_bc_scores}), real_k4 Stage2 hits={real_res['stage2']['total_hits']} "
        f"(shuffles={shuf_s2_totals}), Positives={len(pos_summary)}/{len(pos_summary)}, Total={total_elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
