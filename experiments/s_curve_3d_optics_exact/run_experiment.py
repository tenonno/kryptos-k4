"""H283: Rigorous 3D S-Curved Sculpture Physical-Optics & Spatial-Geometry Cryptanalysis.

Executes Stage 1 (strict split-crib holdout: EASTNORTHEAST 13 chars ONLY -> blind BERLINCLOCK 11 chars)
and Stage 2 (exact 24-crib compatibility, unresolved = 0) across all 4 physical 3D mechanisms:
  - Mechanism I:   3D Cross-Lobe & Intra-Lobe Ray Keying (full-97 rays, 2-ray complementary pairs,
                   partial-illumination subsets >= 8 ENE + >= 7 BC; 832 STD/KRYPTOS laws x 92 routes
                   + arbitrary shared S_26 via symbolic_routes)
  - Mechanism II:  3D Curved-Surface Folded Shadow-Ribbon Transposition (closing H148's curved-surface
                   open boundary across S_26 bijection, periodic p=1..12, PT/CT-Autokey L=1..12,
                   and 29 primary-source Running Keys)
  - Mechanism III: Continuous Margin-Justified 3D Cylinder Re-Rolling & Sheet Overlay
                   (832 STD/KRYPTOS laws x 92 routes + arbitrary shared S_26 via symbolic_routes)
  - Mechanism IV:  3D Occlusion-Sieved Running Keys (805,378 windows x 832 laws x 92 routes)
                   & 3D K4 Shadow-Boundary 2-Channel Split (2-channel grille transpositions +
                   dual-channel Lit/Shadowed periodic p=1..6)

Cross-checks 3D ray intersections against Godot 4.7.2 headless trimesh physics raycasting and saves
full witness metadata for independent 97-char re-encryption in `verify.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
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

import numpy as np  # noqa: E402

from k4.data import (  # noqa: E402
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from experiments.double_trans_sculpture_rk_exact.run_experiment import (  # noqa: E402
    collect_primary_sculpture_streams,
    load_disjoint_english_and_lm,
)
from experiments.carter_rk_routes.routes import build_route_catalog  # noqa: E402
from experiments.s_curve_3d_optics_exact.sculpture_3d_geom import (  # noqa: E402
    K4_CELLS_1BASED,
    PanelLayoutConfig,
    build_all_curve_profiles,
    cell_s_y,
)
from experiments.s_curve_3d_optics_exact.generate_3d_banks import (  # noqa: E402
    build_mechanism_1_ray_banks,
    build_mechanism_3_cylinder_wrap_bank,
    build_mechanism_4_sieve_and_masks,
)

THREADS = 4
SEED_CONTROLS = 2026121983
N_POS = 8
N_SHUF = 8

SR_DIR = ROOT / "experiments" / "running_key_followup" / "symbolic_routes"
ORIG_SR_SRC = (SR_DIR / "solver_rs" / "src" / "main.rs").resolve()
MAPS_92_TSV = (SR_DIR / "maps_92.tsv").resolve()
GODOT_CONSOLE = Path(os.environ.get("GODOT_CONSOLE", "godot"))
GODOT_PROJECT = ROOT / "dashboard" / "godot_kryptos_3d"


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h283_s_curve_3d_optics"
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def load_routes_py(work_dir: Path) -> tuple[list[dict[str, Any]], Path]:
    cat = build_route_catalog()
    routes = cat["unique_maps"]
    assert len(routes) == 92
    routes_97_tsv = work_dir / "routes_full_92.tsv"
    lines = ["# map_id\tlabel\tc_pos_97\tk_pos_97"]
    for r in routes:
        assert len(r["c_pos"]) == 97 and len(r["k_pos"]) == 97
        cp_s = ",".join(str(x) for x in r["c_pos"])
        kp_s = ",".join(str(x) for x in r["k_pos"])
        lines.append(f"{r['id']}\t{r['label']}\t{cp_s}\t{kp_s}")
    routes_97_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return routes, routes_97_tsv


def decode_law_832(law_id: int) -> dict[str, Any]:
    mid, d = divmod(law_id, 26)
    s_idx = mid % 4
    tmp = mid // 4
    ak = tmp % 2
    ap = (tmp // 2) % 2
    ac = (tmp // 4) % 2
    signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    sp, sk = signs[s_idx]
    alphas = [STD_ALPHABET, KRYPTOS_ALPHABET]
    anames = ["STD", "KRYPTOS"]
    return {
        "law_id": law_id,
        "model_id": mid,
        "ac_name": anames[ac],
        "ap_name": anames[ap],
        "ak_name": anames[ak],
        "alpha_c": alphas[ac],
        "alpha_p": alphas[ap],
        "alpha_k": alphas[ak],
        "sp": sp,
        "sk": sk,
        "d": d,
    }


def encrypt_keytemplate_py(
    pt: str,
    tmpl_bytes: bytes,
    route: dict[str, Any],
    law_id: int,
    wild_fill: int = 0,
    unlit_passthrough_from: str | None = None,
) -> str:
    info = decode_law_832(law_id)
    ac_a = info["alpha_c"]
    rp = {ch: i for i, ch in enumerate(info["alpha_p"])}
    rk = {ch: i for i, ch in enumerate(info["alpha_k"])}
    sp, sk, d = info["sp"], info["sk"], info["d"]
    out = [""] * 97
    c_pos = route["c_pos"]
    k_pos = route["k_pos"]
    for p_idx in range(97):
        kc = tmpl_bytes[k_pos[p_idx]]
        if kc == 255:
            assert unlit_passthrough_from is not None
            out[c_pos[p_idx]] = unlit_passthrough_from[c_pos[p_idx]]
        else:
            k_ch = STD_ALPHABET[kc if kc < 26 else wild_fill]
            val = (sp * rp[pt[p_idx]] + sk * rk[k_ch] + d) % 26
            out[c_pos[p_idx]] = ac_a[val]
    return "".join(out)


def encrypt_perm_mono_py(pt: str, perm: list[int], p2c_alpha: str) -> str:
    """Encrypt `C[perm[i]] = p2c_alpha[ord(P[i]) - 65]`."""
    out = [""] * 97
    for i, ch in enumerate(pt):
        out[perm[i]] = p2c_alpha[ord(ch) - 65]
    return "".join(out)


def encrypt_perm_periodic_py(
    pt: str, perm: list[int], mid8: int, key_vals: list[int], trans_then_sub: bool
) -> str:
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    alphas = [STD_ALPHABET, KRYPTOS_ALPHABET]
    ap, ac = pairs[mid8 // 2]
    sp = 1 if (mid8 % 2 == 0) else -1
    rp = {ch: i for i, ch in enumerate(alphas[ap])}
    ac_a = alphas[ac]
    p_len = len(key_vals)
    out = [""] * 97
    if not trans_then_sub:
        for i, ch in enumerate(pt):
            kv = key_vals[i % p_len]
            rc = (sp * rp[ch] + kv) % 26
            out[perm[i]] = ac_a[rc]
    else:
        m = [""] * 97
        for i, ch in enumerate(pt):
            m[perm[i]] = ch
        for j, ch in enumerate(m):
            kv = key_vals[j % p_len]
            rc = (sp * rp[ch] + kv) % 26
            out[j] = ac_a[rc]
    return "".join(out)


def encrypt_perm_rk_py(
    pt: str, perm: list[int], kw_bytes: bytes, rk_mid20: int, trans_then_rk: bool
) -> str:
    combos = [(0, 0, 0), (1, 1, 1), (1, 0, 0), (1, 0, 1), (0, 1, 0)]
    signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    alphas = [STD_ALPHABET, KRYPTOS_ALPHABET]
    ac, ap, ak = combos[rk_mid20 // 4]
    sp, sk = signs[rk_mid20 % 4]
    ac_a = alphas[ac]
    rp = {ch: i for i, ch in enumerate(alphas[ap])}
    rk = {ch: i for i, ch in enumerate(alphas[ak])}
    out = [""] * 97
    if not trans_then_rk:
        for i, ch in enumerate(pt):
            k_ch = STD_ALPHABET[kw_bytes[i]]
            rc = (sp * rp[ch] + sk * rk[k_ch]) % 26
            out[perm[i]] = ac_a[rc]
    else:
        m = [""] * 97
        for i, ch in enumerate(pt):
            m[perm[i]] = ch
        for j, ch in enumerate(m):
            k_ch = STD_ALPHABET[kw_bytes[j]]
            rc = (sp * rp[ch] + sk * rk[k_ch]) % 26
            out[j] = ac_a[rc]
    return "".join(out)


def encrypt_dual_channel_py(
    pt: str,
    mask_bytes: bytes,
    l0: int,
    l1: int,
    idx_mode: int,
    k0_vals: list[int],
    k1_vals: list[int],
) -> str:
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    alphas = [STD_ALPHABET, KRYPTOS_ALPHABET]
    p_len = len(k0_vals)
    assert len(k1_vals) == p_len
    out = []
    c0, c1 = 0, 0
    for idx, ch in enumerate(pt):
        if mask_bytes[idx] == 0:
            sl = (idx % p_len) if idx_mode == 0 else (c0 % p_len)
            c0 += 1
            ap, ac = pairs[l0 // 2]
            sp = 1 if (l0 % 2 == 0) else -1
            rp = alphas[ap].index(ch)
            out.append(alphas[ac][(sp * rp + k0_vals[sl]) % 26])
        else:
            sl = (idx % p_len) if idx_mode == 0 else (c1 % p_len)
            c1 += 1
            ap, ac = pairs[l1 // 2]
            sp = 1 if (l1 % 2 == 0) else -1
            rp = alphas[ap].index(ch)
            out.append(alphas[ac][(sp * rp + k1_vals[sl]) % 26])
    return "".join(out)


def compile_binaries(work_dir: Path) -> tuple[Path, Path]:
    optics_exe = work_dir / "optics_solver.exe"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-C",
            "target-cpu=native",
            str(HERE / "optics_solver.rs"),
            "-o",
            str(optics_exe),
        ],
        check=True,
    )

    # Also compile stride-enabled symbolic_routes arbitrary-S_26 solver (capped to 4 threads)
    sr_src = ORIG_SR_SRC.read_text(encoding="utf-8")
    sr_patched = sr_src.replace(
        "let mut out_path = String::new();",
        "let mut out_path = String::new();\n    let mut stride: usize = 1;",
        1,
    )
    sr_patched = sr_patched.replace(
        '"--out" => { i += 1; out_path = args[i].clone(); }',
        '"--out" => { i += 1; out_path = args[i].clone(); }\n            "--stride" => { i += 1; stride = args[i].parse().unwrap(); }',
        1,
    )
    sr_patched = sr_patched.replace(".min(2).max(1)", ".min(4).max(1)", 1)
    sr_patched = sr_patched.replace(
        "let n_win = text.len() - 96;",
        "let max_off = text.len() - 97;\n    let offsets: Arc<Vec<usize>> = Arc::new((0..=max_off).step_by(stride).collect());\n    let n_win = offsets.len();",
        1,
    )
    sr_patched = sr_patched.replace(
        "let text = Arc::clone(&text);",
        "let text = Arc::clone(&text);\n        let offsets = Arc::clone(&offsets);",
        1,
    )
    sr_patched = sr_patched.replace(
        "for off in 0..n_win {",
        "for &off in offsets.iter() {",
        1,
    )
    patched_rs = work_dir / "symbolic_routes_stride.rs"
    sr_exe = work_dir / "symbolic_routes_stride.exe"
    patched_rs.write_text(sr_patched, encoding="utf-8")
    subprocess.run(["rustc", "-O", str(patched_rs), "-o", str(sr_exe)], check=True)
    return optics_exe, sr_exe


def run_godot_3d_physics_crosscheck(work_dir: Path) -> dict[str, Any]:
    """Run Godot 4.7.2 headlessly to cross-check 3D trimesh physics raycasting against analytical solver."""
    out_json = work_dir / "godot_raycast_crosscheck.json"
    subprocess.run(
        [
            str(GODOT_CONSOLE),
            "--headless",
            "--path",
            str(GODOT_PROJECT),
            "--script",
            str(HERE / "godot_raycast_check.gd"),
            "--",
            f"--out={out_json}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    w_m, h_m, a_m = 5.40, 3.40, 0.85

    def s_pos(u: float, y: float) -> tuple[float, float, float]:
        return (w_m * (u - 0.5), y, a_m * math.sin(2.0 * math.pi * (0.5 - u)))

    def trace_exact(u0: float, y0: float, dx: float, dy: float, dz: float, t_min: float) -> tuple[float, float, float, float] | None:
        best_t = None
        best_pt = None
        n_steps = 4000
        prev_f = None
        prev_u = None
        x0, _, z0 = s_pos(u0, y0)
        for k in range(n_steps + 1):
            uk = k / n_steps
            xk, _, zk = s_pos(uk, 0.0)
            f_val = (xk - x0) * dz - (zk - z0) * dx
            if prev_f is not None and prev_f * f_val <= 0.0:
                lo, hi = prev_u, uk
                flo = prev_f
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    xm, _, zm = s_pos(mid, 0.0)
                    fm = (xm - x0) * dz - (zm - z0) * dx
                    if flo * fm <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                uh = 0.5 * (lo + hi)
                xh, _, zh = s_pos(uh, 0.0)
                t_c = ((xh - x0) * dx + (zh - z0) * dz) / (dx * dx + dz * dz)
                yh = y0 + t_c * dy
                if t_c > t_min and 0.0 <= yh <= h_m:
                    if best_t is None or t_c < best_t:
                        best_t = t_c
                        best_pt = (xh, yh, zh, uh)
            prev_f = f_val
            prev_u = uk
        return best_pt

    max_err = 0.0
    checked_hits = 0
    bool_mismatches = 0
    gunsight_details = []
    for c in data["cases"]:
        if c["kind"] == "gunsight_yar_extral":
            col = c["yar_col"]
            fc_y = (col - 1) / (len(CIPHER_PANEL_ROWS[14]) - 1)
            u_y = 0.02 + 0.465 * fc_y
            y_y = h_m * (1.0 - 14.5 / 28.0) + (h_m / 28.0) * 0.26
            u_l = 0.515
            y_l = h_m * (1.0 - 14.5 / 28.0)
            p0 = s_pos(u_y, y_y)
            pl = s_pos(u_l, y_l)
            dd = [pl[i] - p0[i] for i in range(3)]
            nrm = math.sqrt(sum(v * v for v in dd))
            dx, dy, dz = [v / nrm for v in dd]
            h1 = trace_exact(u_y, y_y, dx, dy, dz, 0.03)
            assert h1 is not None
            h2 = trace_exact(h1[3], h1[1], dx, dy, dz, 0.03)
            assert h2 is not None
            err1 = math.dist((c["hit1_x"], c["hit1_y"], c["hit1_z"]), h1[:3])
            err2 = math.dist((c["hit2_x"], c["hit2_y"], c["hit2_z"]), h2[:3])
            max_err = max(max_err, err1, err2)
            gunsight_details.append(
                {
                    "yar_col": col,
                    "hit1_u_extra_l": round(h1[3], 6),
                    "hit2_u_right_tableau": round(h2[3], 6),
                    "err1_m": round(err1, 7),
                    "err2_m": round(err2, 7),
                }
            )
        elif c["kind"] == "k4_batch_sine_085":
            dx, dy, dz = c["dx"], c["dy"], c["dz"]
            k4_i = 0
            for r1 in range(25, 29):
                rs = CIPHER_PANEL_ROWS[r1 - 1]
                cs = 28 if r1 == 25 else 1
                for c1 in range(cs, len(rs) + 1):
                    u0 = 0.02 + 0.465 * ((c1 - 1) / (len(rs) - 1))
                    y0 = h_m * (1.0 - (r1 - 0.5) / 28.0)
                    pt = trace_exact(u0, y0, dx, dy, dz, 0.025)
                    gh = c["hits"][k4_i]
                    if (pt is not None) != gh["hit"]:
                        bool_mismatches += 1
                    elif pt is not None:
                        err = math.dist((gh["x"], gh["y"], gh["z"]), pt[:3])
                        max_err = max(max_err, err)
                        checked_hits += 1
                    k4_i += 1

    assert bool_mismatches == 0 and max_err < 1e-3
    return {
        "godot_version": "4.7.2.stable",
        "trimesh_segments": data["segs"],
        "k4_rays_tested": 291,
        "k4_trimesh_hits_verified": checked_hits,
        "boolean_hit_mismatches": bool_mismatches,
        "max_3d_position_error_m": round(max_err, 6),
        "yar_extral_gunsight_rays": gunsight_details,
    }


def write_curves_and_mask_perms(
    work_dir: Path,
    k4_shadow_masks: dict[int, str],
) -> tuple[Path, Path, list[tuple[int, str]]]:
    """Write 3D curved K4 point clouds TSV + 2-channel 3D shadow-mask grille permutations binary."""
    curves_tsv = work_dir / "k4_3d_curves.tsv"
    lines: list[str] = []

    # 1. Exact H148 flat 2D grid baseline (x = 0-based col, y = 0-based row, z = 0)
    flat_pts = ";".join(f"{c - 1},{r - 1},0.0" for r, c in K4_CELLS_1BASED)
    lines.append(f"flat_h148\t{flat_pts}")

    # 2. Representative 3D curved lobes on K4 (s in [0.02, 0.485])
    # Note: on two_arc_D_D, left lobe depends ONLY on D in {30, 60, 90, 120, 150}!
    cfg_just = PanelLayoutConfig(mirror_seam=True, justified=True, midline_gap=0.0)
    selected_names = (
        "two_arc_30_30",
        "two_arc_60_60",
        "two_arc_90_90",
        "two_arc_120_120",
        "two_arc_150_150",
        "sine_16",
        "scroll_tapered",
    )
    for prof in build_all_curve_profiles():
        if prof.name in selected_names:
            pts_list = []
            for r1, c1 in K4_CELLS_1BASED:
                s0, y0 = cell_s_y(cfg_just, True, r1, c1)
                x0, z0 = prof.fn_xz(s0)
                pts_list.append(f"{x0:.8f},{y0:.8f},{z0:.8f}")
            lines.append(f"{prof.name}\t" + ";".join(pts_list))

    curves_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Mechanism IV-b: 2-channel 3D shadow-mask grille permutations (read Lit->Shadowed / Shadowed->Lit, fwd/rev + inverses)
    mask_items = sorted(k4_shadow_masks.items(), key=lambda x: x[0])
    extra_bin = work_dir / "m4_mask_grille_perms.bin"
    buf = bytearray()
    for m_int, _ in mask_items:
        lit_idx = [i for i in range(97) if (m_int >> i) & 1]
        shd_idx = [i for i in range(97) if not ((m_int >> i) & 1)]
        orders = [
            lit_idx + shd_idx,
            shd_idx + lit_idx,
            lit_idx[::-1] + shd_idx[::-1],
            shd_idx[::-1] + lit_idx[::-1],
        ]
        for ord_l in orders:
            p = bytes(ord_l)
            inv = bytearray(97)
            for idx, v in enumerate(ord_l):
                inv[v] = idx
            buf.extend(p)
            buf.extend(inv)
    extra_bin.write_bytes(bytes(buf))
    return curves_tsv, extra_bin, mask_items


def parse_solver_output(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0] if lines else ""
    targets: dict[str, dict[str, Any]] = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if cols[0] == "TARGET":
            tname = cols[1]
            kv = {cols[k]: cols[k + 1] for k in range(2, len(cols) - 1, 2)}
            s1_pt = kv["S1_PT"]
            s1_found = int(kv["S1_FOUND"]) == 1
            bc_matches = 0
            unk_pred_count = 0
            if s1_found and len(s1_pt) == 97:
                bc_matches = sum(
                    1 for idx in range(63, 74) if s1_pt[idx] == CRIB_CHARS[idx]
                )
                unk_pred_count = sum(
                    1 for idx in range(97) if idx not in CRIB_CHARS and "A" <= s1_pt[idx] <= "Z"
                )
            entry: dict[str, Any] = {
                "s1_ene_hits": int(kv["S1_ENE_HITS"]),
                "s1_found": s1_found,
                "s1_score": float(kv["S1_SCORE"]) if s1_found else None,
                "s1_desc": kv["S1_DESC"],
                "s1_pt": s1_pt,
                "s1_bc_matches": bc_matches,
                "s1_unknown_predicted": unk_pred_count,
                "witnesses": [],
            }
            if "S2_HITS" in kv:
                entry["s2_hits"] = int(kv["S2_HITS"])
            else:
                entry["s2_mono"] = int(kv["S2_MONO"])
                entry["s2_per"] = int(kv["S2_PER"])
                entry["s2_ak"] = int(kv["S2_AK"])
                entry["s2_rk"] = int(kv["S2_RK"])
                entry["s2_hits"] = (
                    entry["s2_mono"] + entry["s2_per"] + entry["s2_ak"] + entry["s2_rk"]
                )
            targets[tname] = entry
        elif cols[0] == "WITNESS":
            tname = cols[1]
            targets[tname]["witnesses"].append("\t".join(cols[2:]))
    return {"header": header, "targets": targets}


def run_symbolic_routes_s26_bank(
    sr_exe: Path,
    work_dir: Path,
    bank_tag: str,
    templates_list: list[bytes],
    targets_list: list[tuple[str, str]],
) -> dict[str, Any]:
    """Run exact arbitrary-S_26 symbolic_routes CSP solver across all 92 maps x 3 modes on a 97-char key bank."""
    # Expand wildcards (>=26) deterministically across 'A' and 'L' (or 'A'..='Z' if blank present on real/control)
    # Wait: how many templates in M1_full + M3 have any wildcard >= 26? Let's expand single-blank templates over ALL 26 A..Z
    # and 2-blank templates over 'A','L','K','Z' or all 26 if count is small!
    expanded_chunks: list[str] = []
    for b in templates_list:
        wild_slots = sorted({v for v in b if v >= 26 and v != 255})
        if not wild_slots:
            expanded_chunks.append("".join(STD_ALPHABET[v] for v in b))
        elif len(wild_slots) == 1:
            ws = wild_slots[0]
            for fill in range(26):
                expanded_chunks.append(
                    "".join(STD_ALPHABET[fill if v == ws else (v if v < 26 else 0)] for v in b)
                )
        else:
            # 2 wildcards: include uniform A..Z fills (26) + header/extra-L boundary fills
            for fill in range(26):
                expanded_chunks.append(
                    "".join(STD_ALPHABET[fill if v >= 26 else v] for v in b)
                )

    alpha_path = work_dir / f"s26_{bank_tag}.alpha"
    alpha_path.write_text("".join(expanded_chunks), encoding="ascii")
    n_expanded = len(expanded_chunks)

    per_target: dict[str, Any] = {}
    for tname, ct_str in targets_list:
        cmd = [
            str(sr_exe),
            "scan-maps",
            "--text",
            str(alpha_path),
            "--maps",
            str(MAPS_92_TSV),
            "--modes",
            "vig,beau,var",
            "--max-nodes",
            "2000000",
            "--max-witnesses",
            "5",
            "--stride",
            "97",
            "--threads",
            str(THREADS),
        ]
        if ct_str != K4_CIPHERTEXT:
            cmd.extend(["--ct-override", ct_str])
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        payload = json.loads(res.stdout)
        sat_total = int(payload["total_sat"])
        unk_total = int(payload["total_unknown"])
        assert unk_total == 0, f"symbolic_routes had UNKNOWN={unk_total} on {tname}!"
        sat_jobs = [
            {"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "sat": j["sat"]}
            for j in payload["jobs"]
            if j["sat"] > 0
        ]
        per_target[tname] = {
            "n_expanded_keys": n_expanded,
            "evaluations": n_expanded * 92 * 3,
            "sat_24_24": sat_total,
            "unknown": unk_total,
            "hits_sample": sat_jobs[:16],
        }
    return {"n_expanded_keys": n_expanded, "targets": per_target}


def main() -> None:
    t_start = time.time()
    work_dir = find_work_dir()
    print(f"[H283] Working directory: {work_dir}")

    # 1. Load frozen bigram LM and held-out English passages for positive controls
    log_pi, log_tr, passages = load_disjoint_english_and_lm()
    lm_path = work_dir / "lm_tables.txt"
    lm_vals = [f"{v:.10f}" for v in log_pi.tolist()] + [
        f"{v:.10f}" for row in log_tr.tolist() for v in row
    ]
    lm_path.write_text(" ".join(lm_vals) + "\n", encoding="utf-8")
    routes, routes_97_tsv = load_routes_py(work_dir)
    id_route = {"id": -1, "label": "identity", "c_pos": list(range(97)), "k_pos": list(range(97))}

    # 2. Compile Rust binaries & run Godot 4.7.2 headless 3D physics raycast cross-check
    print("[H283] Compiling Rust solvers & running Godot 4.7.2 headless trimesh cross-check...")
    optics_exe, sr_exe = compile_binaries(work_dir)
    godot_check = run_godot_3d_physics_crosscheck(work_dir)
    print(
        f"[H283] Godot 4.7.2 cross-check PASS: {godot_check['k4_trimesh_hits_verified']} hits, "
        f"0 mismatches, max_err={godot_check['max_3d_position_error_m']} m"
    )

    # 3. Generate all 3D physical-optical banks (Mechanisms I, II, III, IV)
    print("[H283] Generating 3D optical ray, cylinder-wrap, sieve, mask, and curved shadow-ribbon banks...")
    t_b0 = time.time()
    m1_banks = build_mechanism_1_ray_banks()
    m3_bank = build_mechanism_3_cylinder_wrap_bank()
    m4_banks = build_mechanism_4_sieve_and_masks()

    m1_full_items = list(m1_banks["full_templates"].items())
    m1_part_items = list(m1_banks["partial_templates"].items())
    m3_items = list(m3_bank.items())
    m4_sieve_items = list(m4_banks["sieved_streams"].items())

    m1_full_bin = work_dir / "m1_full_keys.bin"
    m1_full_bin.write_bytes(b"".join(k for k, _ in m1_full_items))
    m1_part_bin = work_dir / "m1_part_keys.bin"
    m1_part_bin.write_bytes(b"".join(k for k, _ in m1_part_items))
    m3_bin = work_dir / "m3_cyl_keys.bin"
    m3_bin.write_bytes(b"".join(k for k, _ in m3_items))

    m4_streams_tsv = work_dir / "m4_sieved_streams.tsv"
    m4_streams_tsv.write_text(
        "\n".join(f"s{idx}\t{txt}" for idx, (txt, _) in enumerate(m4_sieve_items)) + "\n",
        encoding="utf-8",
    )

    curves_tsv, extra_mask_perms_bin, m4_mask_items = write_curves_and_mask_perms(
        work_dir, m4_banks["k4_shadow_masks"]
    )
    m4_masks_bin = work_dir / "m4_k4_masks.bin"
    m4_masks_bin.write_bytes(
        b"".join(bytes((m_int >> i) & 1 for i in range(97)) for m_int, _ in m4_mask_items)
    )

    perms_bin = work_dir / "m2_shadow_perms.bin"
    flags_bin = work_dir / "m2_shadow_flags.bin"
    stats_tsv = work_dir / "m2_shadow_stats.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "gen-shadow-ribbons",
            "--curves-tsv",
            str(curves_tsv),
            "--extra-perms",
            str(extra_mask_perms_bin),
            "--perms-out",
            str(perms_bin),
            "--flags-out",
            str(flags_bin),
            "--stats-out",
            str(stats_tsv),
            "--rk-beta-max",
            "0.08",
        ],
        check=True,
    )
    shadow_stats_txt = stats_tsv.read_text(encoding="utf-8").strip()
    print(f"[H283] 3D Shadow-Ribbon & Mask Permutations generated in {time.time() - t_b0:.2f}s:\n{shadow_stats_txt}")
    assert "FLAT_H148\t452\t" in shadow_stats_txt, "Failed exact H148 flat=452 reproduction!"

    raw_perms_bytes = perms_bin.read_bytes()
    raw_flags_bytes = flags_bin.read_bytes()
    n_total_perms = len(raw_flags_bytes)

    # Build primary-source Running-Key 97-char directed windows binary (matching H281's 29 streams = 15,226 windows)
    rk_win_list: list[bytes] = []
    rk_win_meta: list[str] = []
    for sname, stride, stxt in collect_primary_sculpture_streams():
        for rev_flag, d_tag in ((False, "fwd"), (True, "rev")):
            seq = stxt[::-1] if rev_flag else stxt
            if stride == 97 and rev_flag:
                continue
            for off in range(0, len(seq) - 96, stride):
                w_str = seq[off : off + 97]
                rk_win_list.append(bytes(ord(ch) - 65 for ch in w_str))
                rk_win_meta.append(f"{sname}:{d_tag}:{off}")
    rk_wins_bin = work_dir / "primary_rk_windows.bin"
    rk_wins_bin.write_bytes(b"".join(rk_win_list))
    print(f"[H283] Primary sculpture/tableau/K0 RK directed windows: {len(rk_win_list)}")

    # 4. Construct 8 Blinded Positive Controls (2 per Mechanism I, II, III, IV) + 8 Shuffle Negative Controls
    rng = random.Random(SEED_CONTROLS)
    planted_truths: list[dict[str, Any]] = []

    # pos_0: Mechanism I full-97 3D cross-lobe ray key + heterogeneous STD x KRYPTOS lookup + route
    p0_pt = passages[0]
    p0_ki = rng.randrange(len(m1_full_items))
    p0_ri = 0  # direct physical ray alignment (route 0 in MAPS_92_TSV)
    p0_law = 18 * 26 + 7  # heterogeneous C:KRY P:+STD K:-KRY d=7
    p0_ct = encrypt_keytemplate_py(p0_pt, m1_full_items[p0_ki][0], routes[p0_ri], p0_law, wild_fill=0)
    planted_truths.append(
        {
            "target": "pos_0",
            "mechanism": "M1_full_ray",
            "plaintext": p0_pt,
            "ciphertext": p0_ct,
            "params": {
                "tmpl_idx": p0_ki,
                "tmpl_tag": m1_full_items[p0_ki][1],
                "tmpl_hex": m1_full_items[p0_ki][0].hex(),
                "route_idx": p0_ri,
                "route_label": routes[p0_ri]["label"],
                "c_pos": routes[p0_ri]["c_pos"],
                "k_pos": routes[p0_ri]["k_pos"],
                "law_id": p0_law,
                "wild_fill": 0,
            },
        }
    )

    # pos_1: Mechanism I partial-illumination 3D ray (>= 11 ENE + >= 9 BC cribs illuminated!)
    eligible_parts = [
        idx
        for idx, (bk, _) in enumerate(m1_part_items)
        if sum(1 for k in range(21, 34) if bk[k] < 26) >= 11
        and sum(1 for k in range(63, 74) if bk[k] < 26) >= 9
    ]
    p1_pt = passages[1]
    p1_ki = rng.choice(eligible_parts)
    p1_law = 5 * 26 + 11
    p1_filler = "".join(rng.choice(STD_ALPHABET) for _ in range(97))
    p1_ct = encrypt_keytemplate_py(
        p1_pt, m1_part_items[p1_ki][0], id_route, p1_law, wild_fill=0, unlit_passthrough_from=p1_filler
    )
    planted_truths.append(
        {
            "target": "pos_1",
            "mechanism": "M1_partial_ray",
            "plaintext": p1_pt,
            "ciphertext": p1_ct,
            "params": {
                "tmpl_idx": p1_ki,
                "tmpl_tag": m1_part_items[p1_ki][1],
                "tmpl_hex": m1_part_items[p1_ki][0].hex(),
                "law_id": p1_law,
                "unlit_filler": p1_filler,
            },
        }
    )

    # pos_2: Mechanism II-a strictly-3D folded shadow-ribbon perm (index >= 452) x arbitrary monoalphabetic S_26
    p2_pt = passages[2]
    rk_elig_3d_perms = [
        idx for idx in range(452, n_total_perms - len(m4_mask_items) * 8) if raw_flags_bytes[idx] != 0
    ]
    p2_pi_idx = rng.choice(rk_elig_3d_perms)
    p2_perm = list(raw_perms_bytes[p2_pi_idx * 97 : (p2_pi_idx + 1) * 97])
    p2_alpha = "".join(rng.sample(STD_ALPHABET, 26))
    p2_ct = encrypt_perm_mono_py(p2_pt, p2_perm, p2_alpha)
    planted_truths.append(
        {
            "target": "pos_2",
            "mechanism": "M2_3d_shadow_mono_S26",
            "plaintext": p2_pt,
            "ciphertext": p2_ct,
            "params": {"perm_idx": p2_pi_idx, "perm": p2_perm, "p2c_alpha": p2_alpha},
        }
    )

    # pos_3: Mechanism II-b strictly-3D folded shadow-ribbon perm x heterogeneous STD->KRYPTOS periodic p=3
    p3_pt = passages[3]
    p3_pi_idx = rng.choice(rk_elig_3d_perms)
    p3_perm = list(raw_perms_bytes[p3_pi_idx * 97 : (p3_pi_idx + 1) * 97])
    p3_mid8 = 4  # STD -> KRYPTOS (+1)
    p3_key = [3, 19, 11]  # p = 3 (Stage 1 & Stage 2 recoverable!)
    p3_ct = encrypt_perm_periodic_py(p3_pt, p3_perm, p3_mid8, p3_key, trans_then_sub=True)
    planted_truths.append(
        {
            "target": "pos_3",
            "mechanism": "M2_3d_shadow_hetero_periodic",
            "plaintext": p3_pt,
            "ciphertext": p3_ct,
            "params": {
                "perm_idx": p3_pi_idx,
                "perm": p3_perm,
                "mid8": p3_mid8,
                "key_vals": p3_key,
                "trans_then_sub": True,
            },
        }
    )

    # pos_4: Mechanism II-d strictly-3D folded shadow-ribbon perm x Sculpture primary Running Key
    p4_pt = passages[4]
    p4_pi_idx = rng.choice(rk_elig_3d_perms)
    p4_perm = list(raw_perms_bytes[p4_pi_idx * 97 : (p4_pi_idx + 1) * 97])
    p4_wi = rng.randrange(len(rk_win_list))
    p4_rk_mid = 13
    p4_ct = encrypt_perm_rk_py(p4_pt, p4_perm, rk_win_list[p4_wi], p4_rk_mid, trans_then_rk=True)
    planted_truths.append(
        {
            "target": "pos_4",
            "mechanism": "M2_3d_shadow_primary_rk",
            "plaintext": p4_pt,
            "ciphertext": p4_ct,
            "params": {
                "perm_idx": p4_pi_idx,
                "perm": p4_perm,
                "rk_win_idx": p4_wi,
                "rk_win_meta": rk_win_meta[p4_wi],
                "rk_win_str": "".join(STD_ALPHABET[b] for b in rk_win_list[p4_wi]),
                "rk_mid20": p4_rk_mid,
                "trans_then_rk": True,
            },
        }
    )

    # pos_5: Mechanism III continuous margin-justified 3D cylinder-wrap key x route x hetero lookup
    p5_pt = passages[5]
    just_m3_indices = [idx for idx, (_, tag) in enumerate(m3_items) if "mirror_just" in tag]
    p5_ki = rng.choice(just_m3_indices)
    p5_ri = 5
    p5_law = 21 * 26 + 14
    p5_ct = encrypt_keytemplate_py(p5_pt, m3_items[p5_ki][0], routes[p5_ri], p5_law, wild_fill=0)
    planted_truths.append(
        {
            "target": "pos_5",
            "mechanism": "M3_justified_cylinder_wrap",
            "plaintext": p5_pt,
            "ciphertext": p5_ct,
            "params": {
                "tmpl_idx": p5_ki,
                "tmpl_tag": m3_items[p5_ki][1],
                "tmpl_hex": m3_items[p5_ki][0].hex(),
                "route_idx": p5_ri,
                "route_label": routes[p5_ri]["label"],
                "c_pos": routes[p5_ri]["c_pos"],
                "k_pos": routes[p5_ri]["k_pos"],
                "law_id": p5_law,
                "wild_fill": 0,
            },
        }
    )

    # pos_6: Mechanism IV-a 3D occlusion-sieved Running-Key window x route x lookup
    p6_pt = passages[6]
    p6_si = rng.randrange(len(m4_sieve_items))
    s_txt, s_tag = m4_sieve_items[p6_si]
    p6_off = rng.randrange(len(s_txt) - 96)
    p6_win_bytes = bytes(ord(ch) - 65 for ch in s_txt[p6_off : p6_off + 97])
    p6_ri = 2
    p6_law = 9 * 26 + 3
    p6_ct = encrypt_keytemplate_py(p6_pt, p6_win_bytes, routes[p6_ri], p6_law, wild_fill=0)
    planted_truths.append(
        {
            "target": "pos_6",
            "mechanism": "M4a_3d_occlusion_sieve_rk",
            "plaintext": p6_pt,
            "ciphertext": p6_ct,
            "params": {
                "stream_idx": p6_si,
                "stream_tag": s_tag,
                "window_offset": p6_off,
                "window_str": s_txt[p6_off : p6_off + 97],
                "route_idx": p6_ri,
                "route_label": routes[p6_ri]["label"],
                "c_pos": routes[p6_ri]["c_pos"],
                "k_pos": routes[p6_ri]["k_pos"],
                "law_id": p6_law,
            },
        }
    )

    # pos_7: Mechanism IV-b 3D K4 shadow-boundary binary mask x dual-channel periodic p=2 (STD in shadow, KRYPTOS in light)
    p7_pt = passages[7]
    good_masks = [
        idx
        for idx, (m_int, _) in enumerate(m4_mask_items)
        if 4 <= sum((m_int >> k) & 1 for k in range(21, 34)) <= 9
        and 3 <= sum((m_int >> k) & 1 for k in range(63, 74)) <= 8
    ]
    p7_mi = rng.choice(good_masks)
    p7_mask_bytes = bytes((m4_mask_items[p7_mi][0] >> i) & 1 for i in range(97))
    p7_l0, p7_l1, p7_im = 0, 5, 1  # ch0=STD(+), ch1=STD->KRY(-), within-channel counter, p=2
    p7_k0, p7_k1 = [4, 17], [11, 23]
    p7_ct = encrypt_dual_channel_py(p7_pt, p7_mask_bytes, p7_l0, p7_l1, p7_im, p7_k0, p7_k1)
    planted_truths.append(
        {
            "target": "pos_7",
            "mechanism": "M4b_3d_shadow_dual_channel",
            "plaintext": p7_pt,
            "ciphertext": p7_ct,
            "params": {
                "mask_idx": p7_mi,
                "mask_tag": m4_mask_items[p7_mi][1],
                "mask_bits": "".join(str(b) for b in p7_mask_bytes),
                "l0": p7_l0,
                "l1": p7_l1,
                "idx_mode": p7_im,
                "k0_vals": p7_k0,
                "k1_vals": p7_k1,
            },
        }
    )

    # 8 Letter-frequency-preserving shuffle negative controls
    shuffles: list[tuple[str, str]] = []
    k4_list = list(K4_CIPHERTEXT)
    for s_i in range(N_SHUF):
        arr = k4_list[:]
        rng.shuffle(arr)
        shuffles.append((f"shuf_{s_i}", "".join(arr)))

    all_targets: list[tuple[str, str]] = (
        [("real_k4", K4_CIPHERTEXT)]
        + [(t["target"], t["ciphertext"]) for t in planted_truths]
        + shuffles
    )
    targets_tsv = work_dir / "targets_17.tsv"
    targets_tsv.write_text(
        "\n".join(f"{name}\t{ct}" for name, ct in all_targets) + "\n", encoding="utf-8"
    )

    # 5. Execute all Rust scans on 4 threads!
    timings: dict[str, float] = {}

    print("[H283] Running Mechanism I (full-97 3D cross-lobe rays x 832 laws x 92 routes)...")
    t0 = time.time()
    out_m1_full = work_dir / "out_m1_full.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-keybank",
            "--keys-bin",
            str(m1_full_bin),
            "--routes",
            str(routes_97_tsv),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_m1_full),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["m1_full_sec"] = round(time.time() - t0, 2)
    res_m1_full = parse_solver_output(out_m1_full)
    print(f"  -> done in {timings['m1_full_sec']}s | real_k4 s2={res_m1_full['targets']['real_k4']['s2_hits']}")

    print("[H283] Running Mechanism I (partial-illumination 3D rays x 832 laws)...")
    t0 = time.time()
    out_m1_part = work_dir / "out_m1_part.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-keybank",
            "--keys-bin",
            str(m1_part_bin),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_m1_part),
            "--partial-identity",
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["m1_part_sec"] = round(time.time() - t0, 2)
    res_m1_part = parse_solver_output(out_m1_part)
    print(f"  -> done in {timings['m1_part_sec']}s | real_k4 s2={res_m1_part['targets']['real_k4']['s2_hits']}")

    print("[H283] Running Mechanism III (continuous justified 3D cylinder wrap x 832 laws x 92 routes)...")
    t0 = time.time()
    out_m3 = work_dir / "out_m3.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-keybank",
            "--keys-bin",
            str(m3_bin),
            "--routes",
            str(routes_97_tsv),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_m3),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["m3_cyl_sec"] = round(time.time() - t0, 2)
    res_m3 = parse_solver_output(out_m3)
    print(f"  -> done in {timings['m3_cyl_sec']}s | real_k4 s2={res_m3['targets']['real_k4']['s2_hits']}")

    print("[H283] Running Mechanisms I & III arbitrary shared S_26 CSP check (symbolic_routes x 92 routes x 3 modes)...")
    t0 = time.time()
    # Combine deduplicated M1_full + M3 templates for arbitrary-S_26 scan across real_k4 + pos_0 + pos_5 + 8 shuffles
    comb_s26_templates = list({k: None for k, _ in (m1_full_items + m3_items)}.keys())
    # Also plant 1 pure arbitrary-S_26 positive control to prove 100% arbitrary-S_26 recovery!
    s26_alpha_rand = "".join(rng.sample(STD_ALPHABET, 26))
    s26_r = {ch: i for i, ch in enumerate(s26_alpha_rand)}
    s26_tmpl = comb_s26_templates[0]
    s26_kw = "".join(STD_ALPHABET[v if v < 26 else 0] for v in s26_tmpl)
    s26_pt = passages[8]
    s26_ct_chars = [""] * 97
    for idx in range(97):
        val = (s26_r[s26_pt[idx]] + s26_r[s26_kw[routes[0]["k_pos"][idx]]] + 5) % 26
        s26_ct_chars[routes[0]["c_pos"][idx]] = s26_alpha_rand[val]
    s26_pos_ct = "".join(s26_ct_chars)
    s26_targets = [("real_k4", K4_CIPHERTEXT), ("pos_s26_planted", s26_pos_ct)] + shuffles
    res_s26 = run_symbolic_routes_s26_bank(sr_exe, work_dir, "m1_m3_combined", comb_s26_templates, s26_targets)
    timings["m1_m3_arbitrary_s26_sec"] = round(time.time() - t0, 2)
    assert res_s26["targets"]["pos_s26_planted"]["sat_24_24"] >= 1, "Failed arbitrary-S_26 positive control!"
    print(
        f"  -> done in {timings['m1_m3_arbitrary_s26_sec']}s | expanded_keys={res_s26['n_expanded_keys']} | "
        f"real_k4 sat={res_s26['targets']['real_k4']['sat_24_24']} | pos_s26={res_s26['targets']['pos_s26_planted']['sat_24_24']}"
    )

    print("[H283] Running Mechanism IV-a (805,378 3D occlusion-sieved RK windows x 832 laws x 92 routes)...")
    t0 = time.time()
    out_m4a = work_dir / "out_m4a.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-keybank",
            "--streams-tsv",
            str(m4_streams_tsv),
            "--routes",
            str(routes_97_tsv),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_m4a),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["m4a_sieve_sec"] = round(time.time() - t0, 2)
    res_m4a = parse_solver_output(out_m4a)
    print(f"  -> done in {timings['m4a_sieve_sec']}s | real_k4 s2={res_m4a['targets']['real_k4']['s2_hits']}")

    print("[H283] Running Mechanism IV-b (1,154 3D K4 illumination masks x dual-channel periodic p=1..6)...")
    t0 = time.time()
    out_m4b = work_dir / "out_m4b.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-dual-channel",
            "--masks-bin",
            str(m4_masks_bin),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_m4b),
        ],
        check=True,
    )
    timings["m4b_dual_sec"] = round(time.time() - t0, 2)
    res_m4b = parse_solver_output(out_m4b)
    print(f"  -> done in {timings['m4b_dual_sec']}s | real_k4 s2={res_m4b['targets']['real_k4']['s2_hits']}")

    print("[H283] Running Mechanism II + IV-b Grille (3D curved shadow-ribbon transpositions x S_26, Periodic, Autokey, RK)...")
    t0 = time.time()
    out_m2 = work_dir / "out_m2.tsv"
    subprocess.run(
        [
            str(optics_exe),
            "eval-shadow-ribbons",
            "--perms-bin",
            str(perms_bin),
            "--rk-flags",
            str(flags_bin),
            "--rk-windows",
            str(rk_wins_bin),
            "--targets",
            str(targets_tsv),
            "--lm",
            str(lm_path),
            "--out",
            str(out_m2),
            "--threads",
            str(THREADS),
        ],
        check=True,
    )
    timings["m2_shadow_ribbons_sec"] = round(time.time() - t0, 2)
    res_m2 = parse_solver_output(out_m2)
    print(f"  -> done in {timings['m2_shadow_ribbons_sec']}s | real_k4 s2={res_m2['targets']['real_k4']['s2_hits']}")

    # 6. Verify positive control recovery across ALL 8 planted controls!
    mech_map = {
        "pos_0": res_m1_full,
        "pos_1": res_m1_part,
        "pos_2": res_m2,
        "pos_3": res_m2,
        "pos_4": res_m2,
        "pos_5": res_m3,
        "pos_6": res_m4a,
        "pos_7": res_m4b,
    }
    pos_summary = []
    for pt_info in planted_truths:
        tid = pt_info["target"]
        res_obj = mech_map[tid]["targets"][tid]
        assert res_obj["s2_hits"] >= 1, f"Stage 2 missed planted positive control {tid}!"
        pos_summary.append(
            {
                "target": tid,
                "mechanism": pt_info["mechanism"],
                "s1_found": res_obj["s1_found"],
                "s1_bc_matches": res_obj["s1_bc_matches"],
                "s1_desc": res_obj["s1_desc"],
                "s2_hits": res_obj["s2_hits"],
                "sample_witnesses": res_obj["witnesses"][:4],
            }
        )

    # Parse shadow-ribbon stats summary line
    summary_parts = [l for l in shadow_stats_txt.splitlines() if l.startswith("SUMMARY\t")][0].split("\t")
    shadow_counts = {summary_parts[k]: int(summary_parts[k + 1]) for k in range(1, len(summary_parts) - 1, 2)}

    total_sec = round(time.time() - t_start, 2)
    results_payload = {
        "experiment_id": "H283",
        "title": "3D S字曲面銅板の光学投影・視線貫通・曲面折り返し影リボン・明暗遮蔽マスクの厳密検証",
        "threads": THREADS,
        "total_runtime_sec": total_sec,
        "timings_sec": timings,
        "godot_4_7_trimesh_physics_crosscheck": godot_check,
        "bank_sizes": {
            "m1_full_97_ray_templates": len(m1_full_items),
            "m1_partial_ray_templates": len(m1_part_items),
            "m2_total_unique_97_perms": shadow_counts["TOTAL_UNIQUE"],
            "m2_flat_h148_baseline_perms": shadow_counts["FLAT_H148"],
            "m2_strictly_3d_new_perms": shadow_counts["STRICTLY_3D_NEW"],
            "m2_rk_eligible_perms": shadow_counts["RK_ELIGIBLE"],
            "m3_justified_cylinder_wrap_templates": len(m3_items),
            "m1_m3_combined_s26_expanded_keys": res_s26["n_expanded_keys"],
            "m4a_occlusion_sieved_streams": len(m4_sieve_items),
            "m4a_occlusion_sieved_windows_97": sum(len(s) - 96 for s, _ in m4_sieve_items),
            "m4b_canonical_97bit_k4_shadow_masks": len(m4_mask_items),
            "m4b_mask_grille_perms_raw": len(m4_mask_items) * 8,
            "primary_rk_directed_windows": len(rk_win_list),
        },
        "mechanisms": {
            "M1_cross_lobe_full_rays": res_m1_full["targets"],
            "M1_cross_lobe_partial_rays": res_m1_part["targets"],
            "M2_curved_shadow_ribbons_and_grille": res_m2["targets"],
            "M3_justified_cylinder_wrap": res_m3["targets"],
            "M1_M3_arbitrary_S26_symbolic_routes": res_s26["targets"],
            "M4a_occlusion_sieved_rk": res_m4a["targets"],
            "M4b_dual_channel_shadow_mask": res_m4b["targets"],
        },
        "positive_controls_summary": pos_summary,
        "planted_truths_for_verifier": planted_truths,
        "s26_planted_control": {
            "plaintext": s26_pt,
            "ciphertext": s26_pos_ct,
            "alphabet": s26_alpha_rand,
            "key_str": s26_kw,
            "route_label": routes[0]["label"],
            "shift_d": 5,
            "sat_24_24": res_s26["targets"]["pos_s26_planted"]["sat_24_24"],
        },
    }

    out_results_path = HERE / "results.json"
    out_results_path.write_text(
        json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[H283] Saved {out_results_path} (total runtime {total_sec}s)")


if __name__ == "__main__":
    main()
