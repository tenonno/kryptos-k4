"""H303: Exact Verification of 26-Letter Visual Matrix Rectangle-Corner Digraphs
       (Playfair, Seriated Playfair, Horizontal/Vertical Two-Square, Four-Square on
        2x13, 13x2, 3x9, and Sculpture-Width 30-Cell 6x5 & 5x6),
       Sculpture Split-Panel 2x13 & 13x2 2D Coordinate Fractionation
       (All 26! Arbitrary Grids & Conjugated-Matrix CM-Bifid),
       and Physical Carved Right-Tableau (incl. Row-N Extra-L) Block Cascade
       x 105,982-Route Transposition Bank.
"""

from __future__ import annotations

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
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    apply_route_py,
    build_64_strips,
    make_cribbed_english_97,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122296
N_SHUFFLES = 10

GEOM_DIMS = {
    "2x13": (2, 13),
    "13x2": (13, 2),
    "3x9": (3, 9),
    "6x5": (6, 5),
    "5x6": (5, 6),
}


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h296_visual_matrix26_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def verify_physical_extral_right_edge_tableau() -> list[str]:
    """Verify from carved `TABLEAU_ROWS[1..27]` that right-edge 26-col alignment `row[-26:]`
       yields 26 bijective permutations of A-Z with Row 'N' (`r=13`) uniquely shifted by +1 due to Extra-L!"""
    rows_26: list[str] = []
    for r in range(26):
        raw_row = TABLEAU_ROWS[1 + r]
        seg = raw_row[-26:]
        assert len(seg) == 26 and len(set(seg)) == 26, f"Row {r} right-26 not a bijection: {seg}"
        sh = 5 if r == 13 else 4
        expected = "".join(KRYPTOS_ALPHABET[(r + sh + c) % 26] for c in range(26))
        assert seg == expected, f"Row {r} mismatch: {seg} vs {expected}"
        rows_26.append(seg)
    return rows_26


def build_pairing_py(span: int, rem_at_zero: bool) -> tuple[list[tuple[int, int]], int]:
    offset, rem_idx = (1, 0) if rem_at_zero else (0, 96)
    pairs: list[tuple[int, int]] = []
    pos = 0
    while pos < 96:
        rem = 96 - pos
        half = min(span, rem // 2)
        for j in range(half):
            pairs.append((offset + pos + j, offset + pos + half + j))
        pos += 2 * half
    assert len(pairs) == 48
    return pairs, rem_idx


def geom_row_col_lens(rows: int, cols: int) -> tuple[list[int], list[int]]:
    rl = [0] * rows
    cl = [0] * cols
    for idx in range(26):
        rl[idx // cols] += 1
        cl[idx % cols] += 1
    return rl, cl


def enc_playfair_26_py(pt: str, alpha: str, geom: str, blank_rule: int, span: int, rem_at_zero: bool) -> str:
    rows, cols = GEOM_DIMS[geom]
    rl, cl = geom_row_col_lens(rows, cols)
    grid: list[str | None] = [alpha[i] if i < 26 else None for i in range(rows * cols)]
    pos = {alpha[i]: (i // cols, i % cols) for i in range(26)}
    pairs, rem_idx = build_pairing_py(span, rem_at_zero)
    out = [""] * N
    out[rem_idx] = pt[rem_idx]
    for ua, ub in pairs:
        p1, p2 = pt[ua], pt[ub]
        if p1 == p2:
            nxt = alpha[(alpha.index(p1) + 1) % 26]
            c1_out, c2_out = nxt, nxt
        else:
            r1, c1 = pos[p1]
            r2, c2 = pos[p2]
            if r1 == r2:
                c1_out = grid[r1 * cols + ((c1 + 1) % rl[r1])]
                c2_out = grid[r2 * cols + ((c2 + 1) % rl[r2])]
            elif c1 == c2:
                c1_out = grid[((r1 + 1) % cl[c1]) * cols + c1]
                c2_out = grid[((r2 + 1) % cl[c2]) * cols + c2]
            else:
                x1 = grid[r1 * cols + c2]
                x2 = grid[r2 * cols + c1]
                if x1 is not None and x2 is not None:
                    c1_out, c2_out = x1, x2
                elif blank_rule == 0:
                    c1_out, c2_out = p2, p1
                else:
                    c1_out, c2_out = p1, p2
        assert c1_out is not None and c2_out is not None
        out[ua], out[ub] = c1_out, c2_out
    return "".join(out)


def enc_twosquare_26_py(pt: str, s1: str, s2: str, geom: str, orient: str, span: int, rem_at_zero: bool) -> str:
    rows, cols = GEOM_DIMS[geom]
    _, cl = geom_row_col_lens(rows, cols)
    g1: list[str | None] = [s1[i] if i < 26 else None for i in range(rows * cols)]
    g2: list[str | None] = [s2[i] if i < 26 else None for i in range(rows * cols)]
    pos1 = {s1[i]: (i // cols, i % cols) for i in range(26)}
    pos2 = {s2[i]: (i // cols, i % cols) for i in range(26)}
    pairs, rem_idx = build_pairing_py(span, rem_at_zero)
    out = [""] * N
    out[rem_idx] = pt[rem_idx]
    for ua, ub in pairs:
        p1, p2 = pt[ua], pt[ub]
        r1, c1 = pos1[p1]
        r2, c2 = pos2[p2]
        if orient == "H":
            x1 = g2[r1 * cols + c2]
            x2 = g1[r2 * cols + c1]
            if x1 is not None and x2 is not None:
                c1_out, c2_out = x1, x2
            else:
                c1_out, c2_out = g2[r2 * cols + c2], g1[r1 * cols + c1]
        else:
            if c1 == c2:
                c1_out = g1[((r1 + 1) % cl[c1]) * cols + c1]
                c2_out = g2[((r2 + 1) % cl[c2]) * cols + c2]
            else:
                x1 = g1[r1 * cols + c2]
                x2 = g2[r2 * cols + c1]
                if x1 is not None and x2 is not None:
                    c1_out, c2_out = x1, x2
                else:
                    c1_out, c2_out = g1[r1 * cols + c1], g2[r2 * cols + c2]
        assert c1_out is not None and c2_out is not None
        out[ua], out[ub] = c1_out, c2_out
    return "".join(out)


def enc_foursquare_26_py(pt: str, sul: str, sur: str, sll: str, slr: str, geom: str, span: int, rem_at_zero: bool) -> str:
    rows, cols = GEOM_DIMS[geom]
    gur: list[str | None] = [sur[i] if i < 26 else None for i in range(rows * cols)]
    gll: list[str | None] = [sll[i] if i < 26 else None for i in range(rows * cols)]
    pul = {sul[i]: (i // cols, i % cols) for i in range(26)}
    plr = {slr[i]: (i // cols, i % cols) for i in range(26)}
    pairs, rem_idx = build_pairing_py(span, rem_at_zero)
    out = [""] * N
    out[rem_idx] = pt[rem_idx]
    for ua, ub in pairs:
        p1, p2 = pt[ua], pt[ub]
        r1, c1 = pul[p1]
        r2, c2 = plr[p2]
        x1 = gur[r1 * cols + c2]
        x2 = gll[r2 * cols + c1]
        if x1 is not None and x2 is not None:
            c1_out, c2_out = x1, x2
        else:
            c1_out, c2_out = gur[r2 * cols + c2], gll[r1 * cols + c1]
        assert c1_out is not None and c2_out is not None
        out[ua], out[ub] = c1_out, c2_out
    return "".join(out)


def enc_cmbifid_py(pt: str, s1: str, s2: str, geom: str, period: int, mode_nm: str) -> str:
    _, cols = GEOM_DIMS[geom]
    pos1 = {s1[i]: i for i in range(26)}
    out: list[str] = []
    for start in range(0, N, period):
        m = min(period, N - start)
        r = [pos1[pt[start + i]] // cols for i in range(m)]
        c = [pos1[pt[start + i]] % cols for i in range(m)]
        for i in range(m):
            if mode_nm == "shift_col1":
                nr, nc = r[i], c[(i + 1) % m]
            elif mode_nm == "shift_col2":
                nr, nc = r[i], c[(i + 2) % m]
            elif mode_nm == "rev_col":
                nr, nc = r[i], c[m - 1 - i]
            elif mode_nm == "rev_row":
                nr, nc = r[m - 1 - i], c[i]
            elif mode_nm == "half_swap_col":
                h = m // 2
                pc = (i + h) if i < h else ((i - h) if i < 2 * h else i)
                nr, nc = r[i], c[pc]
            else:
                raise ValueError(mode_nm)
            out.append(s2[nr * cols + nc])
    return "".join(out)


def enc_tableau_cascade_py(pt: str, op_desc: str, strips_map: dict[str, str], period: int, dir_nm: str) -> str:
    tab_tag, fmode = op_desc.split("/")
    if tab_tag == "ExtraL_RightEdge":
        body = [
            [KRYPTOS_ALPHABET[(r + (5 if r == 13 else 4) + c) % 26] for c in range(26)]
            for r in range(26)
        ]
    else:
        assert tab_tag.startswith("Tab_")
        st = strips_map[tab_tag[4:]]
        body = [[st[(r + c) % 26] for c in range(26)] for r in range(26)]

    def f_enc(x_ch: str, y_ch: str) -> str:
        if fmode == "RowSTD_ScanBody":
            r = ord(x_ch) - 65
            return STD_ALPHABET[body[r].index(y_ch)]
        if fmode == "RowSTD_ColSTD":
            r = ord(x_ch) - 65
            return body[r][ord(y_ch) - 65]
        if fmode == "RowKRY_ScanBody":
            r = KRYPTOS_ALPHABET.index(x_ch)
            return STD_ALPHABET[body[r].index(y_ch)]
        if fmode == "RowKRY_ColSTD":
            r = KRYPTOS_ALPHABET.index(x_ch)
            return body[r][ord(y_ch) - 65]
        raise ValueError(fmode)

    u_out = [""] * N
    for start in range(0, N, period):
        m = min(period, N - start)
        if m == 1:
            u_out[start] = f_enc("A", pt[start])
        elif dir_nm == "fwd":
            u_out[start] = f_enc(pt[start + m - 1], pt[start])
            for i in range(1, m):
                u_out[start + i] = f_enc(u_out[start + i - 1], pt[start + i])
        else:
            u_out[start + m - 1] = f_enc(pt[start], pt[start + m - 1])
            for i in range(m - 2, -1, -1):
                u_out[start + i] = f_enc(u_out[start + i + 1], pt[start + i])
    return "".join(u_out)


def verify_witness_97_py(
    w: dict[str, Any],
    ct_expected: str,
    strips_map: dict[str, str],
    routes_map: dict[str, tuple[int, ...]],
) -> None:
    """Independent pure-Python 97-char forward re-encryption check for any H303 witness."""
    pt = w["pt"]
    assert check_cribs(pt) == (24, 24), f"Witness crib mismatch: {pt}"
    desc = w["desc"]
    rt_nm = desc.rsplit("/rt=", 1)[1]
    rt = routes_map[rt_nm]
    kv = dict(seg.split("=", 1) for seg in w["key_spec"].split(";"))
    order = kv["order"]

    def wrap_order(fn_sub) -> str:
        if order == "SubTrans":
            return apply_route_py(fn_sub(pt), rt)
        return fn_sub(apply_route_py(pt, rt))

    fam = w["family"]
    if fam.startswith("PartA"):
        dg_parts = kv["digraph"].split("/")
        pr_s, pr_rem = kv["pair"].split("_")
        span = int(pr_s[1:])
        rem0 = pr_rem == "rem0"
        if dg_parts[0] == "PF":
            _, geom, st_nm, br_s = dg_parts
            br = int(br_s[2:])
            re_ct = wrap_order(lambda s: enc_playfair_26_py(s, strips_map[st_nm], geom, br, span, rem0))
        elif dg_parts[0] == "2SQ":
            _, geom, orient, s1_nm, s2_nm = dg_parts
            re_ct = wrap_order(lambda s: enc_twosquare_26_py(s, strips_map[s1_nm], strips_map[s2_nm], geom, orient, span, rem0))
        else:
            _, geom, sul, sur, sll, slr = dg_parts
            re_ct = wrap_order(
                lambda s: enc_foursquare_26_py(
                    s, strips_map[sul], strips_map[sur], strips_map[sll], strips_map[slr], geom, span, rem0
                )
            )
    elif fam.startswith("PartB1"):
        g_str = kv["grid2x13"]
        b_s, m_nm = kv["sched"].split("_", 1)
        per = int(b_s[1:])
        re_ct = wrap_order(lambda s: enc_cmbifid_py(s, g_str, g_str, "2x13", per, m_nm))
    elif fam.startswith("PartB2"):
        geom = kv["geom"]
        s1 = strips_map[kv["s1"]]
        s2 = strips_map[kv["s2"]]
        b_s, m_nm = kv["sched"].split("_", 1)
        per = int(b_s[1:])
        re_ct = wrap_order(lambda s: enc_cmbifid_py(s, s1, s2, geom, per, m_nm))
    elif fam.startswith("PartC"):
        op_desc = kv["op"]
        per = int(kv["B"])
        dir_nm = kv["dir"]
        re_ct = wrap_order(lambda s: enc_tableau_cascade_py(s, op_desc, strips_map, per, dir_nm))
    else:
        raise ValueError(f"Unknown witness family: {fam}")

    assert re_ct == ct_expected, f"97-char re-encryption mismatch for {fam} ({desc})"


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 96)
    strips_map = dict(strips)
    positives: list[dict[str, Any]] = []

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. Sculpture-Width 30-cell `6x5` Playfair (`Playfair -> Trans`, adjacent rem0)
    pt1 = make_cribbed_english_97(windows, 0)
    r1_nm, r1 = pick_route("col_w7_")
    ct1 = apply_route_py(enc_playfair_26_py(pt1, strips[2][1], "6x5", 0, 1, True), r1)
    positives.append({"id": "pos_A1_1_playfair_6x5_sub_trans", "kind": "A1", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. Seriated `s=5` `2x13` Playfair (`Trans -> Playfair`, s=5 rem96)
    pt2 = make_cribbed_english_97(windows, 1)
    r2_nm, r2 = pick_route("amsco_w5_")
    ct2 = enc_playfair_26_py(apply_route_py(pt2, r2), strips[1][1], "2x13", 0, 5, False)
    positives.append({"id": "pos_A1_2_seriated_playfair_s5_2x13_trans_sub", "kind": "A1", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. `6x5` Horizontal Two-Square (`TwoSquare -> Trans`)
    pt3 = make_cribbed_english_97(windows, 2)
    r3_nm, r3 = pick_route("kwcol_")
    ct3 = apply_route_py(enc_twosquare_26_py(pt3, strips[2][1], strips[3][1], "6x5", "H", 1, False), r3)
    positives.append({"id": "pos_A2_1_twosquare_6x5_H_sub_trans", "kind": "A2", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. `2x13` Vertical Two-Square (`Trans -> TwoSquare`)
    pt4 = make_cribbed_english_97(windows, 3)
    r4_nm, r4 = pick_route("spiral_")
    ct4 = enc_twosquare_26_py(apply_route_py(pt4, r4), strips[1][1], strips[4][1], "2x13", "V", 1, True)
    positives.append({"id": "pos_A2_2_twosquare_2x13_V_trans_sub", "kind": "A2", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. `6x5` Four-Square (`FourSquare -> Trans`, also tests BC->ENE holdout!)
    pt5 = make_cribbed_english_97(windows, 4)
    r5_nm, r5 = pick_route("col_w8_")
    ct5 = apply_route_py(
        enc_foursquare_26_py(pt5, KRYPTOS_ALPHABET, strips[2][1], strips[3][1], KRYPTOS_ALPHABET, "6x5", 1, False),
        r5,
    )
    positives.append({"id": "pos_A3_1_foursquare_6x5_sub_trans_holdout", "kind": "A3_hold", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. `5x6` Four-Square (`Trans -> FourSquare`)
    pt6 = make_cribbed_english_97(windows, 5)
    r6_nm, r6 = pick_route("rail_")
    ct6 = enc_foursquare_26_py(
        apply_route_py(pt6, r6), STD_ALPHABET, strips[5][1], strips[6][1], STD_ALPHABET, "5x6", 1, True
    )
    positives.append({"id": "pos_A3_2_foursquare_5x6_trans_sub", "kind": "A3", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. RANDOM 26! Unknown `2x13` Grid Coordinate Re-pairing (`Bifid2x13 -> Trans`, B=7, shift_col1)
    pt7 = make_cribbed_english_97(windows, 6)
    r7_nm, r7 = pick_route("col_w7_")
    rand_g7 = list(string.ascii_uppercase)
    rng.shuffle(rand_g7)
    g7_str = "".join(rand_g7)
    ct7 = apply_route_py(enc_cmbifid_py(pt7, g7_str, g7_str, "2x13", 7, "shift_col1"), r7)
    positives.append({"id": "pos_B1_bifid_2x13_rand26fact_sub_trans", "kind": "B1", "pt": pt7, "ct": ct7, "route": r7_nm})

    # 8. Conjugated-Matrix `2x13` CM-Bifid (`S1=STD_PALIMPSEST, S2=KRYPTOS`, B=9, rev_col, `Trans -> CMBifid`)
    pt8 = make_cribbed_english_97(windows, 7)
    r8_nm, r8 = pick_route("mysz_")
    ct8 = enc_cmbifid_py(apply_route_py(pt8, r8), strips[2][1], KRYPTOS_ALPHABET, "2x13", 9, "rev_col")
    positives.append({"id": "pos_B2_cmbifid_2x13_trans_sub", "kind": "B2", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9. Physical Row-N Extra-L Right-Tableau Block Cascade (`Cascade -> Trans`, B=6, fwd, also tests BC->ENE holdout!)
    pt9 = make_cribbed_english_97(windows, 8)
    r9_nm, r9 = pick_route("col_w6_")
    ct9 = apply_route_py(
        enc_tableau_cascade_py(pt9, "ExtraL_RightEdge/RowSTD_ScanBody", strips_map, 6, "fwd"),
        r9,
    )
    positives.append({"id": "pos_C1_extral_tableau_cascade_B6_holdout", "kind": "C_hold", "pt": pt9, "ct": ct9, "route": r9_nm})

    # 10. Full-97-Char (`B=97`) Physical Right-Tableau Nonlinear Block Cascade (`Trans -> Cascade`, B=97, rev)
    pt10 = make_cribbed_english_97(windows, 9)
    r10_nm, r10 = pick_route("row_")
    ct10 = enc_tableau_cascade_py(
        apply_route_py(pt10, r10), "Tab_KRYPTOS/RowSTD_ScanBody", strips_map, 97, "rev"
    )
    positives.append({"id": "pos_C2_full97_tableau_cascade_trans_sub", "kind": "C", "pt": pt10, "ct": ct10, "route": r10_nm})

    return positives


def build_negative_shuffles() -> list[dict[str, str]]:
    rng = random.Random(SEED + 404)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("visual_matrix26_solver.exe" if os.name == "nt" else "visual_matrix26_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H303: 26-Letter Visual Matrix Digraphs, 2x13 26! & CM-Bifid, and Extra-L Tableau Cascade x 105,982 Routes ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    verify_physical_extral_right_edge_tableau()

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        strips = build_64_strips()
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, strips, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(f"[1/2] Verified carved Extra-L Right-Tableau, built 4,608 26-letter digraphs, 120 2x13 schedules, 5,720 tableau cascades, {len(positives)} positive controls, and {len(routes_list):,} routes")
        print("[2/2] Compiling & running Rust exact visual-matrix / 2x13-26! / tableau-cascade engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--strips", str(strips_tsv),
            "--lm", str(lm_path),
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

        strips_map = dict(strips)
        routes_map = dict(routes_list)
        for wk in ("best_a", "best_b", "best_c"):
            if k4_res[wk] is not None:
                verify_witness_97_py(k4_res[wk], K4_CIPHERTEXT, strips_map, routes_map)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "A1":
                detected = jr["a1_playfair_26_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "A2":
                detected = jr["a2_twosquare_26_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "A3_hold":
                detected = jr["a3_foursquare_26_hits"] > 0 and jr["a_holdout_best_ene"] >= 11
                best_w = jr["best_a"]
            elif kd == "A3":
                detected = jr["a3_foursquare_26_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "B1":
                detected = jr["b1_bifid_2x13_26fact_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "B2":
                detected = jr["b2_cmbifid_fixed_pairs_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "C_hold":
                detected = jr["c_tableau_cascade_hits"] > 0 and jr["c_holdout_best_ene"] == 13
                best_w = jr["best_c"]
            else:
                detected = jr["c_tableau_cascade_hits"] > 0
                best_w = jr["best_c"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert best_w is not None
            verify_witness_97_py(best_w, pos["ct"], strips_map, routes_map)
            exact_97 = best_w["pt"] == pos["pt"]
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "exact_97_recovered": exact_97,
                "holdout_ene_hits": (
                    jr["a_holdout_best_ene"] if kd == "A3_hold"
                    else (jr["c_holdout_best_ene"] if kd == "C_hold" else None)
                ),
                "best_witness": best_w,
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H303",
            "title": "Exact Verification of 26-Letter Visual Matrix Digraphs (Playfair/Two-Square/Four-Square), 2x13 26! & CM-Bifid, and Extra-L Tableau Cascade x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_digraph_tables": raw["n_digraph_tables"],
            "n_bifid_schedules": raw["n_bifid_schedules"],
            "n_cascade_schemes": raw["n_cascade_schemes"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a1_playfair_26_hits": [s["a1_playfair_26_hits"] for s in sh_res],
                "a2_twosquare_26_hits": [s["a2_twosquare_26_hits"] for s in sh_res],
                "a3_foursquare_26_hits": [s["a3_foursquare_26_hits"] for s in sh_res],
                "a_holdout_best_ene": [s["a_holdout_best_ene"] for s in sh_res],
                "b1_bifid_2x13_26fact_hits": [s["b1_bifid_2x13_26fact_hits"] for s in sh_res],
                "b2_cmbifid_fixed_pairs_hits": [s["b2_cmbifid_fixed_pairs_hits"] for s in sh_res],
                "b2_cmbifid_any_26fact_pair_survivors": [s["b2_cmbifid_any_26fact_pair_survivors"] for s in sh_res],
                "c_tableau_cascade_hits": [s["c_tableau_cascade_hits"] for s in sh_res],
                "c_holdout_best_ene": [s["c_holdout_best_ene"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H303 K4 Summary ===")
        print(
            f"  Part A (26-Letter Digraphs x 105,982 Routes): Playfair={k4_res['a1_playfair_26_hits']}, "
            f"Two-Square={k4_res['a2_twosquare_26_hits']}, Four-Square={k4_res['a3_foursquare_26_hits']} | "
            f"Holdout ENE={k4_res['a_holdout_best_ene']}/13"
        )
        print(
            f"  Part B (2x13/13x2 Coordinate Fractionation x 120 Scheds): All-26! 2x13={k4_res['b1_bifid_2x13_26fact_hits']}, "
            f"Fixed/Conj CM-Bifid={k4_res['b2_cmbifid_fixed_pairs_hits']} | "
            f"(26!)^2 Cap2-Survivors={k4_res['b2_cmbifid_any_26fact_pair_survivors']} vs shuffles {[s['b2_cmbifid_any_26fact_pair_survivors'] for s in sh_res]}"
        )
        print(
            f"  Part C (Physical Carved Right-Tableau incl. Extra-L Cascade 5,720 schemes): hits={k4_res['c_tableau_cascade_hits']} | "
            f"Holdout ENE={k4_res['c_holdout_best_ene']}/13"
        )
        print(
            f"  Positive controls detected & 97-char re-encrypted: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}, "
            f"exact 97/97 PT recovered: {sum(1 for r in pos_reports if r['exact_97_recovered'])}/{len(pos_reports)}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "visual_matrix26_solver.exe", "visual_matrix26_solver", "visual_matrix26_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
