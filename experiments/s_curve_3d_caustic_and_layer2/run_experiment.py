"""H284: 3D Concave-Copper Specular Mirror Caustics, Langley Diurnal Time-Varying Solar Keys,
and Two-Layer `Sanborn 3D Visual Layer x Scheidt Matrix Layer` (`X LAYER TWO`) Exact Verification.

Executes Stage 1 (strict split-crib holdout: EASTNORTHEAST 13 chars ONLY -> blind BERLINCLOCK 11 chars)
and Stage 2 (exact 24-crib compatibility, unresolved = 0) across:
  - Mechanism A: 3D Concave-Copper Specular Mirror Caustic Keying (A1: full & partial cross-lobe caustic
                 keys x 832 laws x 92 routes + arbitrary S_26) & Caustic Focal-Crossing Row-Inverting
                 Ground Projection Orders (A2: x S_26, Periodic p=1..12, Autokey L=1..8, Primary RK)
  - Mechanism B: Langley Diurnal Solar Orbit & Shadow-Terminator Crossing Time-Varying Keys
                 (B1: terminator-crossing instant keys; B2: equal-time-step diurnal sweep keys;
                 closing H148's "time-varying key" boundary x 832 laws x 92 routes + arbitrary S_26)
  - Mechanism C: Two-Layer `Sanborn 3D Visual Layer tau x Scheidt Matrix Layer sigma (all w! for w=2..9)`
                 across all 6 composition patterns (all 3 substitution layers):
                   - C1: Homogeneous & Heterogeneous STD/KRYPTOS Periodic p=2..12
                   - C2: All 29 Primary Sculpture / Tableau / K0-Morse / K1-3 Running Keys (15,174 windows x 20 models)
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
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from experiments.carter_rk_routes.routes import build_route_catalog  # noqa: E402
from experiments.double_trans_sculpture_rk_exact.run_experiment import (  # noqa: E402
    apply_map_str,
    build_all_20_model_labels,
    build_col_stage_map,
    collect_primary_sculpture_streams,
    decrypt_pattern_97,
    load_disjoint_english_and_lm,
    parse_model_label,
    rk_enc_str,
)
from experiments.s_curve_3d_optics_exact.run_experiment import (  # noqa: E402
    MAPS_92_TSV,
    ORIG_SR_SRC,
    encrypt_keytemplate_py,
    encrypt_perm_periodic_py,
    parse_solver_output,
    run_symbolic_routes_s26_bank,
)
from experiments.s_curve_3d_caustic_and_layer2.generate_h284_banks import (  # noqa: E402
    build_mechanism_a_caustic_banks,
    build_mechanism_b_diurnal_time_varying_keys,
    build_mechanism_c_3d_visual_taus,
)

THREADS = 4
SEED_H284 = 2026121984
N_SHUF = 6
MAX_W_LAYER2 = 9


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h284_caustic_and_layer2"
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def compile_h284_binaries(work_dir: Path) -> tuple[Path, Path, Path, Path]:
    optics_rs = ROOT / "experiments" / "s_curve_3d_optics_exact" / "optics_solver.rs"
    l2_per_rs = HERE / "layer2_periodic_solver.rs"
    l2_rk_rs = ROOT / "experiments" / "double_trans_sculpture_rk_exact" / "scanner.rs"

    optics_exe = work_dir / "optics_solver.exe"
    l2_per_exe = work_dir / "layer2_periodic_solver.exe"
    l2_rk_exe = work_dir / "layer2_rk_scanner.exe"

    for src, dst in ((optics_rs, optics_exe), (l2_per_rs, l2_per_exe), (l2_rk_rs, l2_rk_exe)):
        subprocess.run(
            ["rustc", "--edition=2021", "-O", "-C", "target-cpu=native", str(src), "-o", str(dst)],
            check=True,
        )

    sr_src = ORIG_SR_SRC.read_text(encoding="utf-8")
    sr_patched = (
        sr_src.replace(
            "let mut out_path = String::new();",
            "let mut out_path = String::new();\n    let mut stride: usize = 1;",
            1,
        )
        .replace(
            '"--out" => { i += 1; out_path = args[i].clone(); }',
            '"--out" => { i += 1; out_path = args[i].clone(); }\n            "--stride" => { i += 1; stride = args[i].parse().unwrap(); }',
            1,
        )
        .replace(".min(2).max(1)", ".min(4).max(1)", 1)
        .replace(
            "let n_win = text.len() - 96;",
            "let max_off = text.len() - 97;\n    let offsets: Arc<Vec<usize>> = Arc::new((0..=max_off).step_by(stride).collect());\n    let n_win = offsets.len();",
            1,
        )
        .replace(
            "let text = Arc::clone(&text);",
            "let text = Arc::clone(&text);\n        let offsets = Arc::clone(&offsets);",
            1,
        )
        .replace("for off in 0..n_win {", "for &off in offsets.iter() {", 1)
    )
    patched_rs = work_dir / "symbolic_routes_stride.rs"
    sr_exe = work_dir / "symbolic_routes_stride.exe"
    patched_rs.write_text(sr_patched, encoding="utf-8")
    subprocess.run(["rustc", "-O", str(patched_rs), "-o", str(sr_exe)], check=True)
    return optics_exe, sr_exe, l2_per_exe, l2_rk_exe


def encrypt_layer2_periodic_py(
    pt: str,
    tau_map: list[int],
    w: int,
    pi: list[int],
    sigma_inv: bool,
    pattern: str,
    mid8: int,
    key_vals: list[int],
) -> str:
    """Encrypt 97-char plaintext under two-layer `tau` (`out[tau[u]] = in[u]`) + columnar `sigma` + periodic."""
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    alphas = (STD_ALPHABET, KRYPTOS_ALPHABET)
    ap, ac = pairs[mid8 // 2]
    sp = 1 if (mid8 % 2 == 0) else -1
    a_p, a_c = alphas[ap], alphas[ac]
    p_len = len(key_vals)

    def sub_fn(s: str) -> str:
        return "".join(a_c[(sp * a_p.index(ch) + key_vals[idx % p_len]) % 26] for idx, ch in enumerate(s))

    sigma_map = build_col_stage_map(97, w, pi, sigma_inv)
    if pattern == "S_tau_sigma":
        return apply_map_str(apply_map_str(sub_fn(pt), tau_map), sigma_map)
    if pattern == "tau_S_sigma":
        return apply_map_str(sub_fn(apply_map_str(pt, tau_map)), sigma_map)
    if pattern == "tau_sigma_S":
        return sub_fn(apply_map_str(apply_map_str(pt, tau_map), sigma_map))
    if pattern == "S_sigma_tau":
        return apply_map_str(apply_map_str(sub_fn(pt), sigma_map), tau_map)
    if pattern == "sigma_S_tau":
        return apply_map_str(sub_fn(apply_map_str(pt, sigma_map)), tau_map)
    if pattern == "sigma_tau_S":
        return sub_fn(apply_map_str(apply_map_str(pt, sigma_map), tau_map))
    raise ValueError(pattern)


def encrypt_layer2_rk_py(
    pt: str,
    tau_map: list[int],
    w: int,
    pi: list[int],
    sigma_inv: bool,
    pattern: str,
    key_win: str,
    model_label: str,
) -> str:
    mdl = parse_model_label(model_label)
    sigma_map = build_col_stage_map(97, w, pi, sigma_inv)
    if pattern == "RK_tau_sigma":
        return apply_map_str(apply_map_str(rk_enc_str(pt, key_win, mdl), tau_map), sigma_map)
    if pattern == "tau_RK_sigma":
        return apply_map_str(rk_enc_str(apply_map_str(pt, tau_map), key_win, mdl), sigma_map)
    if pattern == "tau_sigma_RK":
        return rk_enc_str(apply_map_str(apply_map_str(pt, tau_map), sigma_map), key_win, mdl)
    if pattern == "RK_sigma_tau":
        return apply_map_str(apply_map_str(rk_enc_str(pt, key_win, mdl), sigma_map), tau_map)
    if pattern == "sigma_RK_tau":
        return apply_map_str(rk_enc_str(apply_map_str(pt, sigma_map), key_win, mdl), tau_map)
    if pattern == "sigma_tau_RK":
        return rk_enc_str(apply_map_str(apply_map_str(pt, sigma_map), tau_map), key_win, mdl)
    raise ValueError(pattern)


def score_non_bc_py(pt: str, log_pi, log_tr) -> float:
    s = 0.0
    cnt = 0
    for a, b in ((0, 63), (74, 97)):
        prev = -1
        for idx in range(a, b):
            ch = ord(pt[idx]) - 65
            if 0 <= ch < 26:
                s += float(log_tr[prev, ch]) if prev >= 0 else float(log_pi[ch])
                cnt += 1
                prev = ch
            else:
                prev = -1
    return s / max(cnt, 1)


def main() -> None:
    t_start = time.time()
    work_dir = find_work_dir()
    print(f"[H284] Working directory: {work_dir}")

    log_pi, log_tr, passages = load_disjoint_english_and_lm()
    lm_path = work_dir / "lm_tables.txt"
    lm_vals = [f"{v:.10f}" for v in log_pi.tolist()] + [
        f"{v:.10f}" for row in log_tr.tolist() for v in row
    ]
    lm_path.write_text(" ".join(lm_vals) + "\n", encoding="utf-8")

    routes = build_route_catalog()["unique_maps"]
    routes_97_tsv = work_dir / "routes_full_92.tsv"
    r_lines = ["# map_id\tlabel\tc_pos_97\tk_pos_97"]
    for r in routes:
        r_lines.append(
            f"{r['id']}\t{r['label']}\t{','.join(map(str, r['c_pos']))}\t{','.join(map(str, r['k_pos']))}"
        )
    routes_97_tsv.write_text("\n".join(r_lines) + "\n", encoding="utf-8")

    print("[H284] Compiling 4 Rust solvers...")
    optics_exe, sr_exe, l2_per_exe, l2_rk_exe = compile_h284_binaries(work_dir)

    print("[H284] Generating Mechanism A (Caustic), Mechanism B (Diurnal Solar), and Mechanism C (3D Visual Taus)...")
    ma = build_mechanism_a_caustic_banks()
    mb = build_mechanism_b_diurnal_time_varying_keys()
    mc_taus = build_mechanism_c_3d_visual_taus(ma["caustic_perms"])

    a1_full_items = list(ma["caustic_full_keys"].items())
    a1_part_items = list(ma["caustic_partial_keys"].items())
    a2_perm_items = list(ma["caustic_perms"].items())
    b_dyn_items = list(mb.items())

    a1_full_bin = work_dir / "a1_caustic_full.bin"
    a1_full_bin.write_bytes(b"".join(k for k, _ in a1_full_items))
    a1_part_bin = work_dir / "a1_caustic_part.bin"
    a1_part_bin.write_bytes(b"".join(k for k, _ in a1_part_items))
    b_dyn_bin = work_dir / "b_diurnal_keys.bin"
    b_dyn_bin.write_bytes(b"".join(k for k, _ in b_dyn_items))

    a2_perms_bin = work_dir / "a2_caustic_perms.bin"
    a2_perms_bin.write_bytes(b"".join(bytes(p) for p, _ in a2_perm_items))
    a2_flags_bin = work_dir / "a2_caustic_flags.bin"
    a2_flags_bin.write_bytes(b"\x01" * len(a2_perm_items))

    taus_tsv = work_dir / "c_3d_visual_taus.tsv"
    taus_tsv.write_text(
        "\n".join(f"{name}\t{','.join(map(str, mp))}" for name, mp in mc_taus) + "\n",
        encoding="utf-8",
    )
    tau_dict = {name: mp for name, mp in mc_taus}

    primary_streams = collect_primary_sculpture_streams()
    streams_manifest = work_dir / "primary_streams.tsv"
    streams_manifest.write_text(
        "\n".join(f"{sn}\t{st}\t{txt}" for sn, st, txt in primary_streams) + "\n",
        encoding="utf-8",
    )
    stream_dict = {sn: txt for sn, _, txt in primary_streams}

    rk_win_list: list[bytes] = []
    for sname, stride, stxt in primary_streams:
        for rev_flag in (False, True):
            if stride == 97 and rev_flag:
                continue
            seq = stxt[::-1] if rev_flag else stxt
            for off in range(0, len(seq) - 96, stride):
                rk_win_list.append(bytes(ord(ch) - 65 for ch in seq[off : off + 97]))
    rk_wins_bin = work_dir / "primary_rk_windows.bin"
    rk_wins_bin.write_bytes(b"".join(rk_win_list))

    # Build 6 Blinded Positive Controls (covering A1, A2, B1, B2, C1, C2) + 6 Shuffle Negative Controls
    rng = random.Random(SEED_H284)
    planted_truths: list[dict[str, Any]] = []

    # pos_0: Mechanism A1 concave-copper specular caustic cross-lobe key
    p0_pt = passages[9]
    p0_ki = rng.randrange(len(a1_full_items))
    p0_ri = 0
    p0_law = 16 * 26 + 9
    p0_ct = encrypt_keytemplate_py(p0_pt, a1_full_items[p0_ki][0], routes[p0_ri], p0_law, wild_fill=0)
    planted_truths.append(
        {
            "target": "pos_0",
            "mechanism": "A1_caustic_full_key",
            "plaintext": p0_pt,
            "ciphertext": p0_ct,
            "params": {
                "tmpl_idx": p0_ki,
                "tmpl_tag": a1_full_items[p0_ki][1],
                "tmpl_hex": a1_full_items[p0_ki][0].hex(),
                "route_idx": p0_ri,
                "c_pos": routes[p0_ri]["c_pos"],
                "k_pos": routes[p0_ri]["k_pos"],
                "law_id": p0_law,
                "wild_fill": 0,
            },
        }
    )

    # pos_1: Mechanism A2 3D caustic focal-crossing row-inverting ground order x hetero periodic p=3
    p1_pt = passages[10]
    p1_pi = rng.randrange(len(a2_perm_items))
    p1_perm = list(a2_perm_items[p1_pi][0])
    p1_mid8 = 6  # KRY -> STD (+1)
    p1_key = [7, 18, 2]
    p1_ct = encrypt_perm_periodic_py(p1_pt, p1_perm, p1_mid8, p1_key, trans_then_sub=True)
    planted_truths.append(
        {
            "target": "pos_1",
            "mechanism": "A2_caustic_row_invert_periodic",
            "plaintext": p1_pt,
            "ciphertext": p1_ct,
            "params": {
                "perm_idx": p1_pi,
                "perm_tag": a2_perm_items[p1_pi][1],
                "perm": p1_perm,
                "mid8": p1_mid8,
                "key_vals": p1_key,
                "trans_then_sub": True,
            },
        }
    )

    # pos_2: Mechanism B1 Langley shadow-terminator crossing instant solar key
    p2_pt = passages[11]
    b1_indices = [idx for idx, (_, tag) in enumerate(b_dyn_items) if tag.startswith("B1_")]
    p2_ki = rng.choice(b1_indices)
    p2_ri = 0
    p2_law = 11 * 26 + 5
    p2_ct = encrypt_keytemplate_py(p2_pt, b_dyn_items[p2_ki][0], routes[p2_ri], p2_law, wild_fill=0)
    planted_truths.append(
        {
            "target": "pos_2",
            "mechanism": "B1_solar_terminator_key",
            "plaintext": p2_pt,
            "ciphertext": p2_ct,
            "params": {
                "tmpl_idx": p2_ki,
                "tmpl_tag": b_dyn_items[p2_ki][1],
                "tmpl_hex": b_dyn_items[p2_ki][0].hex(),
                "route_idx": p2_ri,
                "c_pos": routes[p2_ri]["c_pos"],
                "k_pos": routes[p2_ri]["k_pos"],
                "law_id": p2_law,
                "wild_fill": 0,
            },
        }
    )

    # pos_3: Mechanism B2 Langley equal-time-step diurnal sweep dynamic key
    p3_pt = passages[12]
    b2_indices = [idx for idx, (_, tag) in enumerate(b_dyn_items) if tag.startswith("B2_")]
    p3_ki = rng.choice(b2_indices)
    p3_ri = 4
    p3_law = 22 * 26 + 17
    p3_ct = encrypt_keytemplate_py(p3_pt, b_dyn_items[p3_ki][0], routes[p3_ri], p3_law, wild_fill=0)
    planted_truths.append(
        {
            "target": "pos_3",
            "mechanism": "B2_solar_diurnal_sweep_key",
            "plaintext": p3_pt,
            "ciphertext": p3_ct,
            "params": {
                "tmpl_idx": p3_ki,
                "tmpl_tag": b_dyn_items[p3_ki][1],
                "tmpl_hex": b_dyn_items[p3_ki][0].hex(),
                "route_idx": p3_ri,
                "c_pos": routes[p3_ri]["c_pos"],
                "k_pos": routes[p3_ri]["k_pos"],
                "law_id": p3_law,
                "wild_fill": 0,
            },
        }
    )

    # pos_4: Mechanism C1 `X LAYER TWO` (3D Visual V-fold tau x Columnar w=7 middle sandwich x STD->KRYPTOS p=3)
    p4_pt = passages[13]
    p4_tau_name, p4_tau_map = mc_taus[17]
    p4_w = 7
    p4_col_pi = [4, 1, 6, 0, 5, 2, 3]
    p4_pat = "tau_S_sigma"  # middle sandwich layer!
    p4_mid8 = 5             # STD -> KRYPTOS (-1)
    p4_key = [12, 4, 21]    # p = 3 (recoverable in both Stage 1 w<=7,p<=3 AND Stage 2 w<=9,p<=12!)
    p4_ct = encrypt_layer2_periodic_py(
        p4_pt, p4_tau_map, p4_w, p4_col_pi, False, p4_pat, p4_mid8, p4_key
    )
    planted_truths.append(
        {
            "target": "pos_4",
            "mechanism": "C1_layer2_3d_visual_x_matrix_periodic",
            "plaintext": p4_pt,
            "ciphertext": p4_ct,
            "params": {
                "tau_name": p4_tau_name,
                "tau_map": p4_tau_map,
                "w": p4_w,
                "col_pi": p4_col_pi,
                "sigma_inv": False,
                "pattern": p4_pat,
                "mid8": p4_mid8,
                "key_vals": p4_key,
            },
        }
    )

    # pos_5: Mechanism C2 `X LAYER TWO` (3D Visual Caustic/Grille tau x Columnar w=7 x Sculpture Primary RK)
    p5_pt = passages[14]
    p5_tau_name, p5_tau_map = mc_taus[-15]
    p5_w = 7
    p5_col_pi = [2, 5, 0, 6, 3, 1, 4]
    p5_pat = "sigma_RK_tau"  # middle sandwich layer!
    p5_stream_name, _, p5_stream_txt = primary_streams[0]  # sculpture/left_rows
    p5_off = 42
    p5_kw = p5_stream_txt[p5_off : p5_off + 97]
    p5_mdl_lbl = build_all_20_model_labels()[14]  # heterogeneous KRY/STD/KRY
    p5_ct = encrypt_layer2_rk_py(
        p5_pt, p5_tau_map, p5_w, p5_col_pi, True, p5_pat, p5_kw, p5_mdl_lbl
    )
    planted_truths.append(
        {
            "target": "pos_5",
            "mechanism": "C2_layer2_3d_visual_x_matrix_rk",
            "plaintext": p5_pt,
            "ciphertext": p5_ct,
            "params": {
                "tau_name": p5_tau_name,
                "tau_map": p5_tau_map,
                "w": p5_w,
                "col_pi": p5_col_pi,
                "sigma_inv": True,
                "pattern": p5_pat,
                "stream_name": p5_stream_name,
                "win_offset": p5_off,
                "key_win": p5_kw,
                "model_label": p5_mdl_lbl,
            },
        }
    )

    shuffles: list[tuple[str, str]] = []
    k4_list = list(K4_CIPHERTEXT)
    for s_i in range(N_SHUF):
        arr = k4_list[:]
        rng.shuffle(arr)
        shuffles.append((f"shuf_{s_i}", "".join(arr)))

    all_targets = (
        [("real_k4", K4_CIPHERTEXT)]
        + [(t["target"], t["ciphertext"]) for t in planted_truths]
        + shuffles
    )
    targets_tsv = work_dir / "targets_13.tsv"
    targets_tsv.write_text(
        "\n".join(f"{name}\t{ct}" for name, ct in all_targets) + "\n", encoding="utf-8"
    )

    timings: dict[str, float] = {}

    # 1. Mechanism A1 (Specular Caustic Keys)
    print(f"[H284] Running Mechanism A1-full ({len(a1_full_items)} specular caustic keys x 832 laws x 92 routes)...")
    t0 = time.time()
    out_a1_full = work_dir / "out_a1_full.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-keybank",
            "--keys-bin",
            str(a1_full_bin),
            "--routes",
            str(routes_97_tsv),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_a1_full),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["a1_caustic_full_sec"] = round(time.time() - t0, 2)
    res_a1_full = parse_solver_output(out_a1_full)
    print(f"  -> done in {timings['a1_caustic_full_sec']}s | real_k4 s2={res_a1_full['targets']['real_k4']['s2_hits']}")

    res_a1_part: dict[str, Any] = {"targets": {}}
    if a1_part_items:
        print(f"[H284] Running Mechanism A1-partial ({len(a1_part_items)} partial caustic keys x 832 laws)...")
        t0 = time.time()
        out_a1_part = work_dir / "out_a1_part.tsv"
        subprocess.run(
            [
                str(optics_exe),
                "eval-keybank",
                "--keys-bin",
                str(a1_part_bin),
                "--targets",
                str(targets_tsv),
                "--lm",
                str(lm_path),
                "--out",
                str(out_a1_part),
                "--partial-identity",
                "--threads",
                str(THREADS),
            ],
            check=True,
        )
        timings["a1_caustic_part_sec"] = round(time.time() - t0, 2)
        res_a1_part = parse_solver_output(out_a1_part)
        print(f"  -> done in {timings['a1_caustic_part_sec']}s | real_k4 s2={res_a1_part['targets']['real_k4']['s2_hits']}")

    # 2. Mechanism A2 (Caustic Focal-Crossing Row-Inverting Ground Orders)
    print(f"[H284] Running Mechanism A2 ({len(a2_perm_items)} 3D caustic focal-crossing orders x S26, Periodic, Autokey, RK)...")
    t0 = time.time()
    out_a2 = work_dir / "out_a2_caustic_orders.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-shadow-ribbons",
            "--perms-bin",
            str(a2_perms_bin),
            "--rk-flags",
            str(a2_flags_bin),
            "--rk-windows",
            str(rk_wins_bin),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_a2),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["a2_caustic_orders_sec"] = round(time.time() - t0, 2)
    res_a2 = parse_solver_output(out_a2)
    print(f"  -> done in {timings['a2_caustic_orders_sec']}s | real_k4 s2={res_a2['targets']['real_k4']['s2_hits']}")

    # 3. Mechanism B (Langley Diurnal Solar Orbit & Terminator-Crossing Time-Varying Keys)
    print(f"[H284] Running Mechanism B ({len(b_dyn_items)} diurnal time-varying solar keys x 832 laws x 92 routes)...")
    t0 = time.time()
    out_b = work_dir / "out_b_diurnal.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-keybank",
            "--keys-bin",
            str(b_dyn_bin),
            "--routes",
            str(routes_97_tsv),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_b),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["b_diurnal_solar_sec"] = round(time.time() - t0, 2)
    res_b = parse_solver_output(out_b)
    print(f"  -> done in {timings['b_diurnal_solar_sec']}s | real_k4 s2={res_b['targets']['real_k4']['s2_hits']}")

    # Arbitrary S_26 check across combined A1-full + B diurnal key bank
    print("[H284] Running Mechanisms A1 + B arbitrary shared S_26 CSP check (symbolic_routes x 92 routes x 3 modes)...")
    t0 = time.time()
    comb_ab_templates = list({k: None for k, _ in (a1_full_items + b_dyn_items)}.keys())
    s26_alpha = "".join(rng.sample(STD_ALPHABET, 26))
    s26_r = {ch: i for i, ch in enumerate(s26_alpha)}
    s26_kw = "".join(STD_ALPHABET[v if v < 26 else 0] for v in comb_ab_templates[0])
    s26_pt = passages[15]
    s26_ct_arr = [""] * 97
    for idx in range(97):
        val = (s26_r[s26_pt[idx]] + s26_r[s26_kw[routes[0]["k_pos"][idx]]] + 3) % 26
        s26_ct_arr[routes[0]["c_pos"][idx]] = s26_alpha[val]
    s26_pos_ct = "".join(s26_ct_arr)
    s26_targets = [("real_k4", K4_CIPHERTEXT), ("pos_s26_ab", s26_pos_ct)] + shuffles
    res_ab_s26 = run_symbolic_routes_s26_bank(sr_exe, work_dir, "a1_b_combined", comb_ab_templates, s26_targets)
    timings["a1_b_arbitrary_s26_sec"] = round(time.time() - t0, 2)
    assert res_ab_s26["targets"]["pos_s26_ab"]["sat_24_24"] >= 1
    print(
        f"  -> done in {timings['a1_b_arbitrary_s26_sec']}s | expanded_keys={res_ab_s26['n_expanded_keys']} | "
        f"real_k4 sat={res_ab_s26['targets']['real_k4']['sat_24_24']}"
    )

    # 4. Mechanism C1 (`X LAYER TWO`: 3D Visual Layer x All w! Columnar w=2..9 x Homo/Hetero Periodic p=2..12)
    print(f"[H284] Running Mechanism C1 (`LAYER TWO`: {len(mc_taus)} 3D visual taus x w=2..{MAX_W_LAYER2} all w! x 6 patterns x 8 modes x p=2..12)...")
    t0 = time.time()
    out_c1 = work_dir / "out_c1_layer2_periodic.tsv"
    subprocess.run(
        [
            str(l2_per_exe),
            "--taus",
            str(taus_tsv),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--max-w",
            str(MAX_W_LAYER2),
            "--max-p",
            "12",
            "--s1-max-w",
            "7",
            "--s1-max-p",
            "3",
            "--threads",
            str(THREADS),
            "--out",
            str(out_c1),
        ],
        check=True,
    )
    timings["c1_layer2_periodic_sec"] = round(time.time() - t0, 2)
    res_c1 = parse_solver_output(out_c1)
    print(f"  -> done in {timings['c1_layer2_periodic_sec']}s | header: {res_c1['header']} | real_k4 s2={res_c1['targets']['real_k4']['s2_hits']}")

    # 5. Mechanism C2 (`X LAYER TWO`: 3D Visual Layer x All w! Columnar w=2..9 x 29 Primary Sculpture/Tableau/K0 RK)
    # Run Stage 1 (`EASTNORTHEAST` 13 chars ONLY, w=2..7) and Stage 2 (`24 cribs`, w=2..9) via verified H281 Phi1/Phi2 scanner!
    print(f"[H284] Running Mechanism C2 Stage 1 (`LAYER TWO` RK holdout: ENE 13 chars ONLY, w=2..7)...")
    t0 = time.time()
    out_c2_s1 = work_dir / "out_c2_rk_s1.json"
    subprocess.run(
        [
            str(l2_rk_exe),
            "--streams",
            str(streams_manifest),
            "--taus",
            str(taus_tsv),
            "--targets",
            str(targets_tsv),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--cribs",
            "21:EASTNORTHEAST",
            "--max-w",
            "7",
            "--threads",
            str(THREADS),
            "--max-hits",
            "4096",
            "--out",
            str(out_c2_s1),
        ],
        check=True,
    )
    timings["c2_layer2_rk_s1_sec"] = round(time.time() - t0, 2)
    c2_s1_raw = json.loads(out_c2_s1.read_text(encoding="utf-8"))

    print(f"[H284] Running Mechanism C2 Stage 2 (`LAYER TWO` RK exact 24-crib: w=2..{MAX_W_LAYER2})...")
    t0 = time.time()
    out_c2_s2 = work_dir / "out_c2_rk_s2.json"
    subprocess.run(
        [
            str(l2_rk_exe),
            "--streams",
            str(streams_manifest),
            "--taus",
            str(taus_tsv),
            "--targets",
            str(targets_tsv),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--cribs",
            "21:EASTNORTHEAST,63:BERLINCLOCK",
            "--max-w",
            str(MAX_W_LAYER2),
            "--threads",
            str(THREADS),
            "--max-hits",
            "4096",
            "--out",
            str(out_c2_s2),
        ],
        check=True,
    )
    timings["c2_layer2_rk_s2_sec"] = round(time.time() - t0, 2)
    c2_s2_raw = json.loads(out_c2_s2.read_text(encoding="utf-8"))

    # Aggregate C2 Stage 1 (strictly non-BC bigram selection!) and Stage 2 per target
    ct_by_name = dict(all_targets)
    c2_targets: dict[str, Any] = {}
    for tname, ct_str in all_targets:
        s1_hits_t = [h for h in c2_s1_raw["hits"] if h["target_tag"] == tname]
        best_sc = -1e30
        best_pt = "NONE"
        best_desc = "NONE"
        for h in s1_hits_t:
            raw_stream = stream_dict[h["stream_name"]]
            off = int(h["win_offset"])
            kw_raw = raw_stream[off : off + 97]
            pt_cand = decrypt_pattern_97(
                ct_str,
                h["pattern"],
                tau_dict[h["tau_name"]],
                int(h["sigma_w"]),
                h["sigma_dir"],
                list(h["sigma_pi"]),
                kw_raw,
                h["key_orient"],
                h["model_label"],
            )
            sc = score_non_bc_py(pt_cand, log_pi, log_tr)
            desc = (
                f"{h['pattern']}|{h['tau_name']}|w={h['sigma_w']}|{h['sigma_dir']}|"
                f"{h['stream_name']}:{h['key_orient']}:{h['win_offset']}|{h['model_label']}"
            )
            if best_pt == "NONE" or (abs(sc - best_sc) > 1e-12 and sc > best_sc) or (
                abs(sc - best_sc) <= 1e-12 and desc < best_desc
            ):
                best_sc = sc
                best_pt = pt_cand
                best_desc = desc
        bc_m = (
            sum(1 for idx in range(63, 74) if best_pt[idx] == CRIB_CHARS[idx])
            if best_pt != "NONE"
            else 0
        )
        s2_hits_t = [h for h in c2_s2_raw["hits"] if h["target_tag"] == tname]
        c2_targets[tname] = {
            "s1_ene_hits": len(s1_hits_t),
            "s1_found": best_pt != "NONE",
            "s1_score": round(best_sc, 8) if best_pt != "NONE" else None,
            "s1_desc": best_desc,
            "s1_pt": best_pt,
            "s1_bc_matches": bc_m,
            "s2_hits": len(s2_hits_t),
            "witnesses": s2_hits_t[:16],
        }
    print(
        f"  -> C2 done (S1 {timings['c2_layer2_rk_s1_sec']}s, S2 {timings['c2_layer2_rk_s2_sec']}s) | "
        f"real_k4 S1={c2_targets['real_k4']['s1_ene_hits']}, S2={c2_targets['real_k4']['s2_hits']} | "
        f"pos_5 S1_BC={c2_targets['pos_5']['s1_bc_matches']}/11, S2={c2_targets['pos_5']['s2_hits']}"
    )

    # Verify all 6 planted positive controls recovered!
    mech_map = {
        "pos_0": res_a1_full["targets"],
        "pos_1": res_a2["targets"],
        "pos_2": res_b["targets"],
        "pos_3": res_b["targets"],
        "pos_4": res_c1["targets"],
        "pos_5": c2_targets,
    }
    pos_summary = []
    for pt_info in planted_truths:
        tid = pt_info["target"]
        ro = mech_map[tid][tid]
        assert ro["s2_hits"] >= 1, f"H284 Stage 2 missed planted positive control {tid}!"
        pos_summary.append(
            {
                "target": tid,
                "mechanism": pt_info["mechanism"],
                "s1_found": ro["s1_found"],
                "s1_bc_matches": ro["s1_bc_matches"],
                "s1_desc": ro["s1_desc"],
                "s2_hits": ro["s2_hits"],
            }
        )

    total_sec = round(time.time() - t_start, 2)
    payload = {
        "experiment_id": "H284",
        "title": "3D凹面銅板の鏡面反射コースティック・日周太陽移動（時間変化鍵）・および「3D視覚層 × 行列暗号層（LAYER TWO）」二層合成の厳密検証",
        "threads": THREADS,
        "total_runtime_sec": total_sec,
        "timings_sec": timings,
        "oracles": {
            "c1_layer2_periodic_header": res_c1["header"],
            "c2_layer2_rk_oracle": c2_s2_raw["oracle_scattered_phi_w2_5"],
        },
        "bank_sizes": {
            "a1_caustic_full_keys": len(a1_full_items),
            "a1_caustic_partial_keys": len(a1_part_items),
            "a2_caustic_row_inverting_perms": len(a2_perm_items),
            "b_diurnal_time_varying_solar_keys": len(b_dyn_items),
            "a1_b_combined_s26_expanded_keys": res_ab_s26["n_expanded_keys"],
            "c_3d_visual_taus": len(mc_taus),
            "c_max_columnar_width": MAX_W_LAYER2,
            "c2_primary_rk_directed_windows": c2_s2_raw["directed_windows"],
        },
        "mechanisms": {
            "A1_caustic_full_keys": res_a1_full["targets"],
            "A1_caustic_partial_keys": res_a1_part["targets"],
            "A2_caustic_ground_orders": res_a2["targets"],
            "B_diurnal_time_varying_solar_keys": res_b["targets"],
            "A1_B_arbitrary_S26_symbolic_routes": res_ab_s26["targets"],
            "C1_layer2_3d_visual_x_matrix_periodic": res_c1["targets"],
            "C2_layer2_3d_visual_x_matrix_rk": c2_targets,
        },
        "positive_controls_summary": pos_summary,
        "planted_truths_for_verifier": planted_truths,
        "s26_ab_planted_control": {
            "plaintext": s26_pt,
            "ciphertext": s26_pos_ct,
            "alphabet": s26_alpha,
            "key_str": s26_kw,
            "shift_d": 3,
            "sat_24_24": res_ab_s26["targets"]["pos_s26_ab"]["sat_24_24"],
        },
    }

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[H284] Saved {out_json} (total runtime {total_sec}s)")


if __name__ == "__main__":
    main()
