"""H306: Exact Verification of Progressive Matrix-Shift, Row-Shifted Right-Tableau (incl. Extra-L),
       and Sheared K3-Matrix Non-Periodic 97-Char Key Generators (`"Original Matrix + Shifts"`)
       x 105,982-Route Transposition Bank.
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
    check_cribs,
)
from k4.k123 import K3_CIPHERTEXT_RAW, decrypt_k3_steps  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS, letters  # noqa: E402
from experiments.sculpture_two_layer_cross_key_exact.run_experiment import (  # noqa: E402
    enc_shift_model_py,
    verify_witness_97_py,
)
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
SEED = 2026122299
N_SHUFFLES = 10

GEOMS_7 = [
    ("2x13", 2, 13),
    ("13x2", 13, 2),
    ("3x9", 3, 9),
    ("6x5", 6, 5),
    ("5x6", 5, 6),
    ("4x7", 4, 7),
    ("7x4", 7, 4),
]

ANOMALY_SHIFT_SEQS: list[tuple[str, list[int]]] = [
    ("4_5_7", [4, 5, 7]),
    ("4_5_7_32", [4, 5, 7, 32]),
    ("YAR", [24, 0, 17]),
    ("YARL", [24, 0, 17, 11]),
    ("XKLE", [23, 10, 11, 4]),
    ("CHBR", [2, 7, 1, 17]),
    ("OBKR", [14, 1, 10, 17]),
    ("coords_2_25_6_25_17_28", [2, 25, 6, 25, 17, 28]),
    ("typos_57_116_11", [57, 116, 11]),
    ("fib_1_2_3_5_8_13", [1, 2, 3, 5, 8, 13]),
]


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h299_prog_matrix_key_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def read_ragged_rows_by_col(rows_list: list[list[str]]) -> str:
    max_c = max(len(r) for r in rows_list)
    return "".join(r[c] for c in range(max_c) for r in rows_list if c < len(r))


def read_rect_grid_4ways(grid: list[str]) -> list[tuple[str, str]]:
    """Return 4 non-trivial 2D readouts (`col_tb`, `col_boust`, `diag_se`, `diag_sw`) of an `R x W` rectangular grid."""
    rmax = len(grid)
    w = len(grid[0])
    col_tb = "".join(grid[r][c] for c in range(w) for r in range(rmax))
    col_boust = "".join(
        ( "".join(grid[r][c] for r in range(rmax)) if (c % 2 == 0) else "".join(grid[r][c] for r in range(rmax - 1, -1, -1)) )
        for c in range(w)
    )
    diag_se = "".join(grid[r][(c0 + r) % w] for c0 in range(w) for r in range(rmax))
    diag_sw = "".join(grid[r][(c0 - r) % w] for c0 in range(w) for r in range(rmax))
    return [("col_tb", col_tb), ("col_boust", col_boust), ("diag_se", diag_se), ("diag_sw", diag_sw)]


def build_all_matrix_shift_streams(strips: list[tuple[str, str]]) -> list[tuple[int, int, str, str]]:
    """Build deterministic `(fam, is_prim, name, letters)` streams across M1, M2, and M3."""
    out: list[tuple[int, int, str, str]] = []

    # ========================================================================
    # FAMILY M1: 26-Letter Matrix Progressive Pass-by-Pass Shift Streams
    # ========================================================================
    shear_pairs = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 1), (-1, 1)]
    for si, (s_nm, al) in enumerate(strips):
        is_core = si < 16
        for g_nm, rows, cols in GEOMS_7:
            base_rows: list[list[str]] = []
            for r in range(rows):
                seg = [al[r * cols + c] for c in range(cols) if r * cols + c < 26]
                if seg:
                    base_rows.append(seg)
            nr = len(base_rows)

            # M1a: Per-pass row shear `(q * (alpha * r + beta)) % len(row_r)` across 5 passes (130 chars)
            for a_sh, b_sh in shear_pairs:
                buf_row: list[str] = []
                buf_col: list[str] = []
                for q in range(5):
                    sh_rows = []
                    for r, rw in enumerate(base_rows):
                        ln = len(rw)
                        sh = (q * (a_sh * r + b_sh)) % ln
                        sh_rows.append(rw[sh:] + rw[:sh])
                    buf_row.append("".join("".join(rw) for rw in sh_rows))
                    buf_col.append(read_ragged_rows_by_col(sh_rows))
                pr = 1 if (is_core and g_nm in ("2x13", "6x5") and (a_sh, b_sh) in ((0, 1), (1, 1))) else 0
                out.append((0, pr, f"M1a_{s_nm}_{g_nm}_sh{a_sh}_{b_sh}_row", "".join(buf_row)))
                out.append((0, pr, f"M1a_{s_nm}_{g_nm}_sh{a_sh}_{b_sh}_col", "".join(buf_col)))

            # M1b: Anomaly sequence cumulative row/pass shifts across 5 passes (130 chars)
            if si < 32:
                for seq_nm, seq in ANOMALY_SHIFT_SEQS:
                    cur_rows = [rw[:] for rw in base_rows]
                    buf_r: list[str] = []
                    buf_c: list[str] = []
                    step_idx = 0
                    for _ in range(5):
                        buf_r.append("".join("".join(rw) for rw in cur_rows))
                        buf_c.append(read_ragged_rows_by_col(cur_rows))
                        for r in range(nr):
                            ln = len(cur_rows[r])
                            sh = seq[step_idx % len(seq)] % ln
                            step_idx += 1
                            cur_rows[r] = cur_rows[r][sh:] + cur_rows[r][:sh]
                    pr = 1 if (is_core and g_nm in ("2x13", "6x5")) else 0
                    out.append((0, pr, f"M1b_{s_nm}_{g_nm}_{seq_nm}_row", "".join(buf_r)))
                    out.append((0, pr, f"M1b_{s_nm}_{g_nm}_{seq_nm}_col", "".join(buf_c)))

            # M1c: ACA Phillips progressive adjacent-row swap across 8 passes (208 chars)
            if nr >= 2:
                cur_rows = [rw[:] for rw in base_rows]
                buf_pr: list[str] = []
                buf_pc: list[str] = []
                for q in range(8):
                    if q > 0:
                        st = (q - 1) % (nr - 1)
                        # Swap prefix of min-length so ragged bottom row stays valid!
                        ml = min(len(cur_rows[st]), len(cur_rows[st + 1]))
                        cur_rows[st][:ml], cur_rows[st + 1][:ml] = cur_rows[st + 1][:ml], cur_rows[st][:ml]
                    buf_pr.append("".join("".join(rw) for rw in cur_rows))
                    buf_pc.append(read_ragged_rows_by_col(cur_rows))
                pr = 1 if is_core else 0
                out.append((0, pr, f"M1c_PhillipsProg_{s_nm}_{g_nm}_row", "".join(buf_pr)))
                out.append((0, pr, f"M1c_PhillipsProg_{s_nm}_{g_nm}_col", "".join(buf_pc)))

    # ========================================================================
    # FAMILY M2: Row-Shifted Sculpture Right-Tableau (`26x26`, `26x30`, & `Extra-L 26x26/26x30`)
    # ========================================================================
    tab_26x26 = [TABLEAU_ROWS[1 + r][1:27] for r in range(26)]
    tab_26x30 = [TABLEAU_ROWS[1 + r][1:31] for r in range(26)]
    tab_extral_26 = [TABLEAU_ROWS[1 + r][-26:] for r in range(26)]
    tab_extral_30 = [TABLEAU_ROWS[1 + r][-30:] for r in range(26)]
    tableaux_4 = [
        ("Tab26x26", tab_26x26),
        ("Tab26x30", tab_26x30),
        ("TabExtraL26", tab_extral_26),
        ("TabExtraL30", tab_extral_30),
    ]

    row_shift_schedules: list[tuple[str, list[int]]] = []
    for s_nm, al in strips[:32]:
        row_shift_schedules.append((f"kw_{s_nm}", [ord(ch) - 65 for ch in al]))
    for seq_nm, seq in ANOMALY_SHIFT_SEQS:
        row_shift_schedules.append((f"anom_{seq_nm}", seq))
    for kw in ("PALIMPSEST", "ABSCISSA", "KRYPTOS", "BERLINCLOCK", "EASTNORTHEAST", "WELTZEITUHR", "IQLUSION", "UNDERGRUUND"):
        row_shift_schedules.append((f"rep_{kw}", [ord(kw[r % len(kw)]) - 65 for r in range(26)]))

    for t_nm, base_tab in tableaux_4:
        w = len(base_tab[0])
        # M2a: Keyword / anomaly independent row shifts (`+` & `-`)
        for sch_nm, seq in row_shift_schedules:
            for sgn, sg_nm in ((1, "pos"), (-1, "neg")):
                sh_grid = []
                for r in range(26):
                    sh = (sgn * seq[r % len(seq)]) % w
                    row_s = base_tab[r]
                    sh_grid.append(row_s[sh:] + row_s[:sh])
                for rd_nm, st_str in read_rect_grid_4ways(sh_grid):
                    out.append((1, 1, f"M2a_{t_nm}_{sch_nm}_{sg_nm}_{rd_nm}", st_str))

        # M2b: Linear shear `s_r = (alpha * r + beta) % W`
        for alpha in range(1, w):
            for beta in (0, 1, 4, 15):
                sh_grid = []
                for r in range(26):
                    sh = (alpha * r + beta) % w
                    row_s = base_tab[r]
                    sh_grid.append(row_s[sh:] + row_s[:sh])
                pr = 1 if beta == 0 else 0
                for rd_nm, st_str in read_rect_grid_4ways(sh_grid):
                    out.append((1, pr, f"M2b_{t_nm}_shear_{alpha}_{beta}_{rd_nm}", st_str))

    # ========================================================================
    # FAMILY M3: Sheared & Anomaly-Shifted K3 Matrices (`14x24, 24x14, 42x8, 8x42`, CT & PT)
    # ========================================================================
    k3_ct = letters(K3_CIPHERTEXT_RAW)
    k3_pt = decrypt_k3_steps()["plaintext"]
    assert len(k3_ct) == 336 and len(k3_pt) == 336

    for src_nm, txt336 in (("K3CT", k3_ct), ("K3PT", k3_pt)):
        for rows, cols in ((14, 24), (24, 14), (42, 8), (8, 42)):
            base_g = [txt336[r * cols : (r + 1) * cols] for r in range(rows)]
            # Linear row shear
            for alpha in range(cols):
                for beta in (0, 1):
                    if alpha == 0 and beta == 0:
                        continue
                    sh_g = []
                    for r in range(rows):
                        sh = (alpha * r + beta) % cols
                        rw = base_g[r]
                        sh_g.append(rw[sh:] + rw[:sh])
                    row_lr = "".join(sh_g)
                    col_tb = "".join(sh_g[r][c] for c in range(cols) for r in range(rows))
                    diag_se = "".join(sh_g[r][(c0 + r) % cols] for c0 in range(cols) for r in range(rows))
                    pr = 1 if beta == 0 else 0
                    out.append((2, pr, f"M3a_{src_nm}_{rows}x{cols}_sh{alpha}_{beta}_row", row_lr))
                    out.append((2, pr, f"M3a_{src_nm}_{rows}x{cols}_sh{alpha}_{beta}_col", col_tb))
                    out.append((2, pr, f"M3a_{src_nm}_{rows}x{cols}_sh{alpha}_{beta}_dse", diag_se))

            # Anomaly / keyword row shifts on K3 matrices
            for seq_nm, seq in ANOMALY_SHIFT_SEQS:
                sh_g = []
                for r in range(rows):
                    sh = seq[r % len(seq)] % cols
                    rw = base_g[r]
                    sh_g.append(rw[sh:] + rw[:sh])
                col_tb = "".join(sh_g[r][c] for c in range(cols) for r in range(rows))
                row_lr = "".join(sh_g)
                out.append((2, 1, f"M3b_{src_nm}_{rows}x{cols}_{seq_nm}_col", col_tb))
                out.append((2, 1, f"M3b_{src_nm}_{rows}x{cols}_{seq_nm}_row", row_lr))

    return out


def build_positive_controls(
    windows: list[str],
    mstreams: list[tuple[int, int, str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 99)
    positives: list[dict[str, Any]] = []

    by_prefix = lambda pref, prim_only=False: [
        (nm, st) for _, ip, nm, st in mstreams if nm.startswith(pref) and (not prim_only or ip == 1)
    ]

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. M1b: `6x5` Anomaly `[4, 5, 7]` Progressive Matrix Key (`w = 0`, `SubTrans` + Holdout!)
    pt1 = make_cribbed_english_97(windows, 0)
    r1_nm, r1 = pick_route("col_w7_")
    _, st1 = by_prefix("M1b_KRYPTOS_6x5_4_5_7_row", True)[0]
    k1 = st1[:N]
    ct1 = apply_route_py(enc_shift_model_py(pt1, k1, "KRY", "KRY", "STD", 1, 1, 5), r1)
    positives.append({"id": "pos_1_M1b_6x5_anom457_sub_trans_holdout", "kind": "M1_hold", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. M1a: `2x13` Shear-Shifted Progressive Matrix Key (`w = 15`, `SubTrans`)
    pt2 = make_cribbed_english_97(windows, 1)
    r2_nm, r2 = pick_route("amsco_w5_")
    _, st2 = by_prefix("M1a_STD_PALIMPSEST_2x13_sh1_1_col")[0]
    k2 = st2[15 : 15 + N]
    ct2 = apply_route_py(enc_shift_model_py(pt2, k2, "STD", "KRY", "KRY", -1, 1, 17), r2)
    positives.append({"id": "pos_2_M1a_2x13_shear_sub_trans", "kind": "M1", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. M1c: Phillips-Progressive Row-Swap Matrix Key (`w = 30`, `SubTrans`)
    pt3 = make_cribbed_english_97(windows, 2)
    r3_nm, r3 = pick_route("kwcol_")
    _, st3 = by_prefix("M1c_PhillipsProg_STD_ABSCISSA_6x5_col")[0]
    k3 = st3[30 : 30 + N]
    ct3 = apply_route_py(enc_shift_model_py(pt3, k3, "KRY", "STD", "STD", 1, -1, 9), r3)
    positives.append({"id": "pos_3_M1c_phillips_prog_6x5_sub_trans", "kind": "M1", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. M2a: `Extra-L 26x30` Right-Tableau Row-Shifted by `XKLE` Read by Columns (`w = 120`, `SubTrans`)
    pt4 = make_cribbed_english_97(windows, 3)
    r4_nm, r4 = pick_route("spiral_")
    _, st4 = by_prefix("M2a_TabExtraL30_anom_XKLE_pos_col_tb")[0]
    k4 = st4[120 : 120 + N]
    ct4 = apply_route_py(enc_shift_model_py(pt4, k4, "KRY", "KRY", "KRY", 1, 1, 21), r4)
    positives.append({"id": "pos_4_M2a_extral30_XKLE_col_sub_trans", "kind": "M2", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. M2a: `26x26` Right-Tableau Row-Shifted by `PALIMPSEST` Read Diagonally (`w = 200`, `SubTrans`)
    pt5 = make_cribbed_english_97(windows, 4)
    r5_nm, r5 = pick_route("col_w8_")
    _, st5 = by_prefix("M2a_Tab26x26_rep_PALIMPSEST_pos_diag_se")[0]
    k5 = st5[200 : 200 + N]
    ct5 = apply_route_py(enc_shift_model_py(pt5, k5, "STD", "STD", "KRY", -1, -1, 12), r5)
    positives.append({"id": "pos_5_M2a_tab26_PALIMPSEST_diag_sub_trans", "kind": "M2", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. M2b: `Extra-L 26x26` Linear-Shear Row-Shifted Boustrophedon Columns (`w = 50`, `SubTrans`)
    pt6 = make_cribbed_english_97(windows, 5)
    r6_nm, r6 = pick_route("rail_")
    _, st6 = by_prefix("M2b_TabExtraL26_shear_7_0_col_boust")[0]
    k6 = st6[50 : 50 + N]
    ct6 = apply_route_py(enc_shift_model_py(pt6, k6, "KRY", "KRY", "STD", 1, 1, 3), r6)
    positives.append({"id": "pos_6_M2b_extral26_shear7_boust_sub_trans", "kind": "M2", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. M3a: K3 `14x24` Ciphertext Matrix Row-Sheared Read by Columns (`w = 80`, `SubTrans`)
    pt7 = make_cribbed_english_97(windows, 6)
    r7_nm, r7 = pick_route("mysz_")
    _, st7 = by_prefix("M3a_K3CT_14x24_sh5_1_col")[0]
    k7 = st7[80 : 80 + N]
    ct7 = apply_route_py(enc_shift_model_py(pt7, k7, "KRY", "STD", "KRY", -1, 1, 8), r7)
    positives.append({"id": "pos_7_M3a_k3ct_14x24_shear_sub_trans", "kind": "M3", "pt": pt7, "ct": ct7, "route": r7_nm})

    # 8. M3b: K3 `8x42` Decrypted Plaintext Matrix Anomaly `YAR` Row-Shifted (`w = 40`, `SubTrans`)
    pt8 = make_cribbed_english_97(windows, 7)
    r8_nm, r8 = pick_route("col_w6_")
    _, st8 = by_prefix("M3b_K3PT_8x42_YAR_col")[0]
    k8 = st8[40 : 40 + N]
    ct8 = apply_route_py(enc_shift_model_py(pt8, k8, "KRY", "KRY", "STD", 1, -1, 15), r8)
    positives.append({"id": "pos_8_M3b_k3pt_8x42_YAR_sub_trans", "kind": "M3", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9. Part B (`Trans -> MatrixKey`): M2a `Extra-L 26x30` Row-Shifted by `YARL` (`w = 0`, `d = 0`)
    pt9 = make_cribbed_english_97(windows, 8)
    r9_nm, r9 = pick_route("col_w7_")
    _, st9 = by_prefix("M2a_TabExtraL30_anom_YARL_pos_col_tb", True)[0]
    k9 = st9[:N]
    ct9 = enc_shift_model_py(apply_route_py(pt9, r9), k9, "KRY", "KRY", "STD", 1, 1, 0)
    positives.append({"id": "pos_9_trans_sub_M2a_extral30_YARL", "kind": "B", "pt": pt9, "ct": ct9, "route": r9_nm})

    # 10. Part B (`Trans -> MatrixKey`): M3b `K3CT 24x14` Row-Shifted by `[57, 116, 11]` (`w = 0`, `d = 0`)
    pt10 = make_cribbed_english_97(windows, 9)
    r10_nm, r10 = pick_route("row_")
    _, st10 = by_prefix("M3b_K3CT_24x14_typos_57_116_11_col", True)[0]
    k10 = st10[:N]
    ct10 = enc_shift_model_py(apply_route_py(pt10, r10), k10, "STD", "KRY", "KRY", -1, 1, 0)
    positives.append({"id": "pos_10_trans_sub_M3b_k3ct_24x14_typos", "kind": "B", "pt": pt10, "ct": ct10, "route": r10_nm})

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
    exe = work_dir / ("prog_matrix_key_solver.exe" if os.name == "nt" else "prog_matrix_key_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H306: Progressive Matrix-Shift, Row-Shifted Right-Tableau (Extra-L) & Sheared K3 Key Generator x 105,982 Routes ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        strips = build_64_strips()
        mstreams = build_all_matrix_shift_streams(strips)
        ms_tsv = work_dir / "matrix_streams.tsv"
        ms_tsv.write_text(
            "\n".join(f"{fam}\t{ip}\t{nm}\t{st}" for fam, ip, nm, st in mstreams) + "\n",
            encoding="utf-8",
        )

        positives = build_positive_controls(windows, mstreams, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(
            f"[1/2] Built {len(mstreams):,} progressive/shifted matrix streams across M1, M2, M3, "
            f"{len(positives)} positive controls, and {len(routes_list):,} routes"
        )
        print("[2/2] Compiling & running Rust exact 60-bit rolling hash-join + 5-crib CSR engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--streams", str(ms_tsv),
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

        routes_map = dict(routes_list)
        for wk in ("best_a", "best_b"):
            if k4_res[wk] is not None:
                verify_witness_97_py(k4_res[wk], K4_CIPHERTEXT, routes_map)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "M1_hold":
                detected = jr["a_m1_prog26_hits"] > 0 and jr["a_holdout_best_ene"] == 13
                best_w = jr["best_a"]
            elif kd == "M1":
                detected = jr["a_m1_prog26_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "M2":
                detected = jr["a_m2_shifted_tableau_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "M3":
                detected = jr["a_m3_sheared_k3_hits"] > 0
                best_w = jr["best_a"]
            else:
                detected = jr["b_trans_sub_hits"] > 0
                best_w = jr["best_b"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert best_w is not None
            verify_witness_97_py(best_w, pos["ct"], routes_map)
            exact_97 = best_w["pt"] == pos["pt"]
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "exact_97_recovered": exact_97,
                "holdout_ene_hits": jr["a_holdout_best_ene"] if kd == "M1_hold" else None,
                "best_witness": best_w,
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H306",
            "title": "Exact Verification of Progressive Matrix-Shift, Row-Shifted Right-Tableau (Extra-L) & Sheared K3 Key Generator x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_matrix_streams": raw["n_matrix_streams"],
            "n_part_a_windows": raw["n_part_a_windows"],
            "n_part_b_primary_keys": raw["n_part_b_primary_keys"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a_m1_prog26_hits": [s["a_m1_prog26_hits"] for s in sh_res],
                "a_m2_shifted_tableau_hits": [s["a_m2_shifted_tableau_hits"] for s in sh_res],
                "a_m3_sheared_k3_hits": [s["a_m3_sheared_k3_hits"] for s in sh_res],
                "a_holdout_best_ene": [s["a_holdout_best_ene"] for s in sh_res],
                "b_trans_sub_hits": [s["b_trans_sub_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H306 K4 Summary ===")
        print(
            f"  Part A ({raw['n_part_a_windows']:,} Matrix-Shift Windows x 832 Models x 105,982 Routes): "
            f"M1(Prog26)={k4_res['a_m1_prog26_hits']}, M2(RowShiftedTableau)={k4_res['a_m2_shifted_tableau_hits']}, "
            f"M3(ShearedK3)={k4_res['a_m3_sheared_k3_hits']} | Holdout ENE={k4_res['a_holdout_best_ene']}/13"
        )
        print(
            f"  Part B (Trans -> MatrixKey {raw['n_part_b_primary_keys']:,} primary w=0 keys x 32 Models x 105,982 Routes): "
            f"hits={k4_res['b_trans_sub_hits']}"
        )
        print(
            f"  Positive controls detected & 97-char re-encrypted: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}, "
            f"exact 97/97 PT recovered: {sum(1 for r in pos_reports if r['exact_97_recovered'])}/{len(pos_reports)}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "prog_matrix_key_solver.exe", "prog_matrix_key_solver", "prog_matrix_key_solver.pdb",
            "raw_out.json", "jobs.tsv", "matrix_streams.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
