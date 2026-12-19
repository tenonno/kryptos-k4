"""Generate deduplicated 3D physical-optical key banks, partial-ray masks, occlusion-sieved
streams, and 3D K4 shadow-boundary masks for H283 (Mechanisms I, III, and IV).
"""

from __future__ import annotations

import math
from typing import Any

from k4.data import K4_CIPHERTEXT, STD_ALPHABET
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS
from .sculpture_3d_geom import (
    CHORD_W,
    HALF_ARC,
    K4_CELLS_1BASED,
    SCREEN_H,
    CurveProfile,
    PanelLayoutConfig,
    build_all_curve_profiles,
    cell_s_y,
    lookup_nearest_cell_on_sheet,
)


def _encode_sheet_char(is_left: bool, row1: int, col1: int, ch: str) -> int:
    """Encode hit character: 0..25 for A..Z, 26..31 for distinct wildcard slots (' ' or '?')."""
    if "A" <= ch <= "Z":
        return ord(ch) - 65
    if not is_left and row1 == 1 and col1 == 1:
        return 26
    if not is_left and row1 == 28 and col1 == 1:
        return 27
    # 4 '?' slots on left panel: (4,7), (8,9), (10,8), (25,27)
    q_map = {(4, 7): 28, (8, 9): 29, (10, 8): 30, (25, 27): 31}
    return q_map.get((row1, col1), 26)


def _all_horiz_curve_hits(
    xs: list[float],
    zs: list[float],
    ss: list[float],
    fn_xz,
    s0: float,
    dx: float,
    dz: float,
    min_ds: float = 0.012,
) -> list[tuple[float, float]]:
    """Return sorted list of (t_horiz > 0.02, s_hit) for horizontal ray (dx, dz) from s0."""
    horiz_sq = dx * dx + dz * dz
    if horiz_sq < 1e-12:
        return []
    x0, z0 = fn_xz(s0)
    hits: list[tuple[float, float]] = []
    n = len(ss) - 1
    prev_s = ss[0]
    prev_valid = abs(prev_s - s0) >= min_ds
    prev_f = (xs[0] - x0) * dz - (zs[0] - z0) * dx
    for k in range(1, n + 1):
        sk = ss[k]
        cur_valid = abs(sk - s0) >= min_ds
        fk = (xs[k] - x0) * dz - (zs[k] - z0) * dx
        if prev_valid and cur_valid and prev_f * fk <= 0.0:
            lo, hi = prev_s, sk
            flo = prev_f
            for _ in range(13):
                mid = 0.5 * (lo + hi)
                xm, zm = fn_xz(mid)
                fm = (xm - x0) * dz - (zm - z0) * dx
                if flo * fm <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            sh = 0.5 * (lo + hi)
            xh, zm = fn_xz(sh)
            t = ((xh - x0) * dx + (zm - z0) * dz) / horiz_sq
            if t > 0.02:
                hits.append((t, sh))
        prev_s = sk
        prev_valid = cur_valid
        prev_f = fk
    hits.sort(key=lambda item: item[0])
    return hits


def build_mechanism_1_ray_banks() -> dict[str, Any]:
    """Generate Mechanism I full-97 ray keys, 2-ray complementary keys, and partial-subset ray keys."""
    profiles = build_all_curve_profiles()
    layouts = [
        PanelLayoutConfig(mirror_seam=ms, justified=ju, midline_gap=mg)
        for ms in (True, False)
        for ju in (True, False)
        for mg in (0.0, 0.35)
    ]

    full_templates: dict[bytes, str] = {}
    partial_templates: dict[bytes, str] = {}

    # Sample horizontal azimuths every 1.0 deg (360 directions) + exact landmark pin azimuths!
    base_az_rads = [math.radians(deg) for deg in range(360)]
    # Vertical slopes tan_el covering [-1.20, +1.20] (both downward solar/window & upward water/stone bounce)
    tan_els = [k * 0.04 for k in range(-30, 31)]

    # Representative profiles for exhaustive parallel+point scan:
    # Recall by Affine Collinearity Theorem, all 5 sine_XX profiles share the exact same cross-lobe
    # parallel-ray manifold up to horizontal angle rescaling! We include all 13 two_arc profiles,
    # sine_16,sine_28, and scroll_tapered!
    scan_profiles = [p for p in profiles if p.kind != "sine" or p.name in ("sine_16", "sine_28")]

    for cfg in layouts:
        k4_sy = [cell_s_y(cfg, True, r, c) for r, c in K4_CELLS_1BASED]
        # Distinct s0 values among the 97 K4 cells (only 31 values since Rows 25..28 all have len 31!)
        uniq_s0 = sorted({round(s, 9): s for s, _ in k4_sy}.items())
        s0_key_list = [k for k, _ in uniq_s0]
        s0_val_map = dict(uniq_s0)
        k4_s_keys = [round(s, 9) for s, _ in k4_sy]

        # Landmark pin pairs for exact pin-registered sightlines
        pins_left = [
            ("YAR_Y", cell_s_y(cfg, True, 15, 4)),
            ("YAR_A", cell_s_y(cfg, True, 15, 5)),
            ("YAR_R", cell_s_y(cfg, True, 15, 7)),
            ("IQLUSION_K", cell_s_y(cfg, True, 2, 25)),
            ("UNDERGRUUND_T", cell_s_y(cfg, True, 6, 25)),
            ("DESPARATLY_A", cell_s_y(cfg, True, 17, 28)),
            ("K4_O", cell_s_y(cfg, True, 25, 28)),
        ]
        pins_right = [
            ("EXTRA_L", cell_s_y(cfg, False, 15, 32)),
            ("TAB_TOP_BLANK", cell_s_y(cfg, False, 1, 1)),
            ("TAB_BOT_BLANK", cell_s_y(cfg, False, 28, 1)),
            ("TAB_R25_C1", cell_s_y(cfg, False, 25, 1)),
            ("TAB_R25_C31", cell_s_y(cfg, False, 25, 31)),
        ]

        for prof in scan_profiles:
            n_samp = 320
            ss = [i / n_samp for i in range(n_samp + 1)]
            pts = [prof.fn_xz(s) for s in ss]
            xs = [p[0] for p in pts]
            zs = [p[1] for p in pts]

            # 1) Exact pin-to-pin parallel 3D rays (both L->R and R->L!)
            pin_rays_3d: list[tuple[str, float, float, float]] = []
            for pl_name, (sl, yl) in pins_left:
                xl, zl = prof.fn_xz(sl)
                for pr_name, (sr, yr) in pins_right:
                    xr, zr = prof.fn_xz(sr)
                    dx, dy, dz = xr - xl, yr - yl, zr - zl
                    hz = math.hypot(dx, dz)
                    if hz > 1e-6:
                        pin_rays_3d.append((f"{pl_name}->{pr_name}", dx / hz, dy / hz, dz / hz))
                        pin_rays_3d.append((f"{pr_name}->{pl_name}", -dx / hz, -dy / hz, -dz / hz))

            for pin_lbl, ux, tan_e, uz in pin_rays_3d:
                h_map = {
                    sk: _all_horiz_curve_hits(xs, zs, ss, prof.fn_xz, s0_val_map[sk], ux, uz)
                    for sk in s0_key_list
                }
                arr = bytearray(97)
                ene_hit = 0
                bc_hit = 0
                tot_hit = 0
                for idx in range(97):
                    y0 = k4_sy[idx][1]
                    code = 255
                    for t_h, s_h in h_map[k4_s_keys[idx]]:
                        yh = y0 + t_h * tan_e
                        cell = lookup_nearest_cell_on_sheet(cfg, s_h, yh)
                        if cell is not None:
                            # Skip identical K4 self-hit
                            if not (cell[0] and (cell[1], cell[2]) == K4_CELLS_1BASED[idx]):
                                code = _encode_sheet_char(*cell)
                                break
                    arr[idx] = code
                    if code != 255:
                        tot_hit += 1
                        if 21 <= idx < 34:
                            ene_hit += 1
                        elif 63 <= idx < 74:
                            bc_hit += 1
                b_key = bytes(arr)
                tag = f"M1_pin|{cfg.label}|{prof.name}|{pin_lbl}"
                if tot_hit == 97:
                    full_templates.setdefault(b_key, tag)
                elif ene_hit >= 8 and bc_hit >= 7:
                    partial_templates.setdefault(b_key, tag)

            # 2) Full 360-deg parallel azimuth x vertical elevation sweep
            ray_partials_for_complement: list[tuple[bytes, str]] = []
            for az_i, az in enumerate(base_az_rads):
                ux, uz = math.cos(az), math.sin(az)
                h_map = {
                    sk: _all_horiz_curve_hits(xs, zs, ss, prof.fn_xz, s0_val_map[sk], ux, uz)
                    for sk in s0_key_list
                }
                if not any(h_map.values()):
                    continue
                for tan_e in tan_els:
                    arr = bytearray(97)
                    ene_hit = 0
                    bc_hit = 0
                    tot_hit = 0
                    for idx in range(97):
                        y0 = k4_sy[idx][1]
                        code = 255
                        for t_h, s_h in h_map[k4_s_keys[idx]]:
                            yh = y0 + t_h * tan_e
                            if 0.0 <= yh <= SCREEN_H:
                                cell = lookup_nearest_cell_on_sheet(cfg, s_h, yh)
                                if cell is not None:
                                    code = _encode_sheet_char(*cell)
                                    break
                        arr[idx] = code
                        if code != 255:
                            tot_hit += 1
                            if 21 <= idx < 34:
                                ene_hit += 1
                            elif 63 <= idx < 74:
                                bc_hit += 1
                    if tot_hit == 97:
                        b_key = bytes(arr)
                        full_templates.setdefault(
                            b_key, f"M1_par|{cfg.label}|{prof.name}|az{az_i}_el{tan_e:+.2f}"
                        )
                    elif ene_hit >= 8 and bc_hit >= 7:
                        b_key = bytes(arr)
                        lbl = f"M1_part|{cfg.label}|{prof.name}|az{az_i}_el{tan_e:+.2f}"
                        partial_templates.setdefault(b_key, lbl)
                        if abs(tan_e) <= 0.24 and (az_i % 6 == 0):
                            ray_partials_for_complement.append((b_key, lbl))

            # 2b) Complementary 2-ray pairs (e.g. primary ray + secondary reflected/opposite ray)
            # Keep distinct coverage masks per (cfg, prof) and pair complementary masks covering 97/97
            by_mask: dict[int, tuple[bytes, str]] = {}
            for bk, lbl in ray_partials_for_complement:
                msk = 0
                for idx, v in enumerate(bk):
                    if v != 255:
                        msk |= 1 << idx
                by_mask.setdefault(msk, (bk, lbl))
            full_97_mask = (1 << 97) - 1
            mask_items = list(by_mask.items())
            for i_m in range(len(mask_items)):
                m1, (b1, l1) = mask_items[i_m]
                for j_m in range(i_m + 1, len(mask_items)):
                    m2, (b2, l2) = mask_items[j_m]
                    if (m1 | m2) == full_97_mask:
                        comb12 = bytes(b1[k] if b1[k] != 255 else b2[k] for k in range(97))
                        comb21 = bytes(b2[k] if b2[k] != 255 else b1[k] for k in range(97))
                        full_templates.setdefault(comb12, f"M1_2ray|{l1}+{l2}")
                        full_templates.setdefault(comb21, f"M1_2ray|{l2}+{l1}")

            # 3) 3D Point-Source / Eye-Sightline rays from courtyard landmarks & arc focal centers
            if cfg.midline_gap == 0.0:
                landmarks_xz = list(prof.focal_points_xz) + [
                    (-2.78, 0.05),   # Petrified wood axis
                    (-2.75, 0.45),   # Bubbling water pool center
                    (-1.15, 1.18),   # White quartz boulder
                    (0.0, 2.20),     # Front courtyard viewer
                    (0.0, -2.20),    # Back courtyard viewer
                    (2.60, 1.50),    # Front-right oblique viewer
                    (-2.60, -1.50),  # Back-left oblique viewer
                ]
                y_sources = [0.05, 0.35, 1.60, 2.80]
                for lx, lz in landmarks_xz:
                    # Precompute forward (source -> K4 -> sheet) and backward (sheet -> K4 -> eye)
                    fwd_h = {}
                    bwd_h = {}
                    for sk in s0_key_list:
                        xk, zk = prof.fn_xz(s0_val_map[sk])
                        dx, dz = xk - lx, zk - lz
                        hz = math.hypot(dx, dz)
                        if hz > 1e-5:
                            fwd_h[sk] = (hz, _all_horiz_curve_hits(xs, zs, ss, prof.fn_xz, s0_val_map[sk], dx / hz, dz / hz))
                            bwd_h[sk] = (hz, _all_horiz_curve_hits(xs, zs, ss, prof.fn_xz, s0_val_map[sk], -dx / hz, -dz / hz))
                    for ys in y_sources:
                        for dir_tag, h_dict, sgn in (("pt_fwd", fwd_h, 1.0), ("pt_bwd", bwd_h, -1.0)):
                            arr = bytearray(97)
                            ene_hit = 0
                            bc_hit = 0
                            tot_hit = 0
                            for idx in range(97):
                                sk = k4_s_keys[idx]
                                if sk not in h_dict:
                                    arr[idx] = 255
                                    continue
                                hz, hits = h_dict[sk]
                                y0 = k4_sy[idx][1]
                                slope_y = sgn * (y0 - ys) / hz
                                code = 255
                                for t_h, s_h in hits:
                                    if dir_tag == "pt_bwd" and t_h >= hz - 0.02:
                                        continue
                                    yh = y0 + t_h * slope_y
                                    if 0.0 <= yh <= SCREEN_H:
                                        cell = lookup_nearest_cell_on_sheet(cfg, s_h, yh)
                                        if cell is not None:
                                            code = _encode_sheet_char(*cell)
                                            break
                                arr[idx] = code
                                if code != 255:
                                    tot_hit += 1
                                    if 21 <= idx < 34:
                                        ene_hit += 1
                                    elif 63 <= idx < 74:
                                        bc_hit += 1
                            b_key = bytes(arr)
                            lbl = f"M1_{dir_tag}|{cfg.label}|{prof.name}|({lx:.2f},{ys:.2f},{lz:.2f})"
                            if tot_hit == 97:
                                full_templates.setdefault(b_key, lbl)
                            elif ene_hit >= 8 and bc_hit >= 7:
                                partial_templates.setdefault(b_key, lbl)

    return {
        "full_templates": full_templates,
        "partial_templates": partial_templates,
    }


def build_mechanism_3_cylinder_wrap_bank() -> dict[bytes, str]:
    """Generate Mechanism III continuous margin-justified 3D cylinder wrap & sheet shift keys."""
    templates: dict[bytes, str] = {}
    layouts = [
        PanelLayoutConfig(mirror_seam=ms, justified=ju, midline_gap=0.0)
        for ms in (True, False)
        for ju in (True, False)
    ]

    # Circumferences C in [0.465, 1.05] + Weltzeituhr 24-facet step wraps + continuous (ds, dy)
    # Note: when rolling the S-sheet [0, 1] onto a cylinder of circumference C:
    # K4 cell at (s_i, y_i) overlays target coordinate s_target = ((s_i + ds) % C) shifted onto
    # Right Tableau [0.515, 0.980] or Left K1..K3 [0.020, 0.485]!
    circumferences = sorted(
        {
            round(c, 5)
            for c in (
                [0.465, 0.480, 0.495, 0.500, 0.515, 0.930, 0.960, 0.980, 1.000]
                + [0.465 * (24.0 / k) for k in range(12, 37)]
                + [0.40 + 0.02 * k for k in range(33)]
            )
        }
    )

    for cfg in layouts:
        k4_sy = [cell_s_y(cfg, True, r, c) for r, c in K4_CELLS_1BASED]

        # A) Direct continuous 2D sheet registration (both panel-fold reflection s -> 1 - s + ds
        # and cylinder translation s -> s + ds) across sub-column ds steps (1/124 of panel!) and all 28 row shifts!
        ds_steps = [k * (0.465 / 93.0) for k in range(-95, 96)]  # 1/3-column resolution!
        dy_rows = [dr * (SCREEN_H / 28.0) for dr in range(-27, 4)]  # hits all rows 1..28

        for reflect in (False, True):
            for dy in dy_rows:
                for ds in ds_steps:
                    arr = bytearray(97)
                    ok = True
                    for idx, (s0, y0) in enumerate(k4_sy):
                        # Wrap onto Right Tableau domain [0.515, 0.980] cyclically
                        s_raw = (1.0 - s0 + ds) if reflect else (0.515 + (s0 - 0.020) + ds)
                        s_tab = 0.515 + ((s_raw - 0.515) % 0.4650001)
                        yh = (y0 + dy) % SCREEN_H
                        cell = lookup_nearest_cell_on_sheet(cfg, s_tab, yh)
                        if cell is None:
                            ok = False
                            break
                        arr[idx] = _encode_sheet_char(*cell)
                    if ok:
                        templates.setdefault(
                            bytes(arr),
                            f"M3_cont_tab|{cfg.label}|ref={int(reflect)}|ds={ds:+.4f}|dy={dy:+.3f}",
                        )

        # B) Cylinder circumferences C wrapping Left K4 onto Right Tableau OR Left K1..K3
        for circ in circumferences:
            for dr in range(-24, 5):
                dy = dr * (SCREEN_H / 28.0)
                for phase_k in range(32):
                    ds = (phase_k / 32.0) * circ
                    # Target on Right Tableau if (s0 + ds) wraps into [0.515, 0.980], or shift by +0.5
                    arr = bytearray(97)
                    ok = True
                    for idx, (s0, y0) in enumerate(k4_sy):
                        s_cyl = (s0 + ds) % circ
                        # Map cylinder angle onto opposite side (+circ/2) of full sheet [0, 1]
                        s_opp = (s0 + 0.5 * circ + ds) % 1.0
                        if 0.493 < s_opp < 0.507:
                            s_opp = 0.515
                        elif s_opp < 0.020:
                            s_opp = 0.020
                        elif s_opp > 0.980:
                            s_opp = 0.980
                        yh = (y0 + dy) % SCREEN_H
                        cell = lookup_nearest_cell_on_sheet(cfg, s_opp, yh)
                        if cell is None or (cell[0] and (cell[1], cell[2]) == K4_CELLS_1BASED[idx]):
                            ok = False
                            break
                        arr[idx] = _encode_sheet_char(*cell)
                    if ok:
                        templates.setdefault(
                            bytes(arr),
                            f"M3_cyl|{cfg.label}|C={circ:.4f}|p={phase_k}|dr={dr}",
                        )

    return templates


def build_mechanism_4_sieve_and_masks() -> dict[str, Any]:
    """Generate Mechanism IV-a 3D occlusion-sieved Running-Key streams and IV-b 97-bit K4 shadow masks."""
    # Load carved & intended K1..K3 plaintext mapped onto exact left-panel non-'?' K1..K3 cells!
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    pt_carved = (
        (root / "experiments" / "sculpture_text_rk" / "streams" / "k123_pt_carved.alpha")
        .read_text(encoding="ascii")
        .strip()
    )
    assert len(pt_carved) == 768

    left_cells_all: list[tuple[int, int, str, str | None]] = []
    pt_cursor = 0
    for r1, row_s in enumerate(CIPHER_PANEL_ROWS, start=1):
        for c1, ch in enumerate(row_s, start=1):
            is_k4 = (r1 == 25 and c1 >= 28) or (r1 >= 26)
            pt_ch: str | None = None
            if not is_k4 and ch != "?":
                pt_ch = pt_carved[pt_cursor]
                pt_cursor += 1
            left_cells_all.append((r1, c1, ch, pt_ch))
    assert pt_cursor == 768

    right_cells_all: list[tuple[int, int, str]] = [
        (r1, c1, ch)
        for r1, row_s in enumerate(TABLEAU_ROWS, start=1)
        for c1, ch in enumerate(row_s, start=1)
        if "A" <= ch <= "Z"
    ]
    assert len(right_cells_all) == 867

    cfg = PanelLayoutConfig(mirror_seam=True, justified=True, midline_gap=0.0)
    rep_profiles = [
        p
        for p in build_all_curve_profiles()
        if p.name in ("two_arc_60_60", "two_arc_90_90", "two_arc_120_120", "two_arc_120_60", "sine_16", "scroll_tapered")
    ]

    # Petrified wood trunk cylinder at left end: center (x_w, z_w) near s=0, radius R_wood = 0.36m, height 3.85m
    sieved_streams: dict[str, str] = {}
    k4_shadow_masks: dict[int, str] = {}

    left_sy = [cell_s_y(cfg, True, r1, c1) for r1, c1, _, _ in left_cells_all]
    right_sy = [cell_s_y(cfg, False, r1, c1) for r1, c1, _ in right_cells_all]
    k4_sy = [cell_s_y(cfg, True, r1, c1) for r1, c1 in K4_CELLS_1BASED]

    for prof in rep_profiles:
        n_samp = 240
        ss = [i / n_samp for i in range(n_samp + 1)]
        pts = [prof.fn_xz(s) for s in ss]
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        xw0, zw0 = prof.fn_xz(0.0)
        wood_x, wood_z, wood_r = xw0 - 0.10, zw0 + 0.04, 0.37

        def blocked_by_wood(x0: float, y0: float, z0: float, ux: float, tan_e: float, uz: float) -> bool:
            # Ray P(t) = (x0 + t*ux, y0 + t*tan_e, z0 + t*uz), t > 0 against cylinder (wood_x, wood_z, wood_r), y in [0, 3.85]
            fx, fz = x0 - wood_x, z0 - wood_z
            b = fx * ux + fz * uz
            c = fx * fx + fz * fz - wood_r * wood_r
            disc = b * b - c
            if disc < 0.0:
                return False
            sq = math.sqrt(disc)
            for t in (-b - sq, -b + sq):
                if t > 0.02:
                    yh = y0 + t * tan_e
                    if 0.0 <= yh <= 3.85:
                        return True
            return False

        # Precompute horizontal sheet hits per unique s across 72 azimuths (every 5 deg)
        all_uniq_s = sorted({round(s, 7): s for s, _ in (left_sy + right_sy)}.items())
        s_val = dict(all_uniq_s)

        for az_deg in range(0, 360, 4):
            az = math.radians(az_deg)
            ux, uz = math.cos(az), math.sin(az)

            # Tangent self-grazing sign on curve: n(s) . (ux, uz) > 0 vs < 0
            h_cache = {
                sk: _all_horiz_curve_hits(xs, zs, ss, prof.fn_xz, sv, ux, uz)
                for sk, sv in all_uniq_s
            }

            for tan_e in (-0.60, -0.30, -0.15, -0.05, 0.0, +0.15, +0.35):
                # 1) K4 97-bit illumination masks:
                #    (a) sheet+wood occlusion mask
                #    (b) wood-only shadow mask
                #    (c) grazing front/back surface normal terminator mask (only for tan_e == 0.0)
                mask_all = 0
                mask_wood = 0
                for idx, (s0, y0) in enumerate(k4_sy):
                    x0, z0 = prof.fn_xz(s0)
                    w_blk = blocked_by_wood(x0, y0, z0, ux, tan_e, uz)
                    s_blk = False
                    for t_h, _ in h_cache[round(s0, 7)]:
                        if 0.0 <= y0 + t_h * tan_e <= SCREEN_H:
                            s_blk = True
                            break
                    if not (w_blk or s_blk):
                        mask_all |= 1 << idx
                    if not w_blk:
                        mask_wood |= 1 << idx

                for m_val, m_kind in ((mask_all, "sheet_wood"), (mask_wood, "wood")):
                    bcnt = m_val.bit_count()
                    if 6 <= bcnt <= 91:
                        # Canonicalize bit-complement symmetry (M and ~M have identical 2-channel partition!)
                        comp = ((1 << 97) - 1) ^ m_val
                        canon = min(m_val, comp)
                        k4_shadow_masks.setdefault(
                            canon, f"M4_mask_{m_kind}|{prof.name}|az{az_deg}|el{tan_e:+.2f}|lit={bcnt}"
                        )

                if tan_e == 0.0:
                    # Curved-surface self-grazing normal terminator: tangent dot ray_perp
                    mask_term = 0
                    ds_eps = 1e-4
                    for idx, (s0, _) in enumerate(k4_sy):
                        xa, za = prof.fn_xz(max(0.0, s0 - ds_eps))
                        xb, zb = prof.fn_xz(min(1.0, s0 + ds_eps))
                        tx, tz = xb - xa, zb - za
                        # Outward normal (-tz, tx)
                        if (-tz * ux + tx * uz) > 0.0:
                            mask_term |= 1 << idx
                    bcnt = mask_term.bit_count()
                    if 6 <= bcnt <= 91:
                        comp = ((1 << 97) - 1) ^ mask_term
                        k4_shadow_masks.setdefault(
                            min(mask_term, comp),
                            f"M4_mask_grazing|{prof.name}|az{az_deg}|lit={bcnt}",
                        )

                # 2) Occlusion-sieved Running-Key streams (every 8 deg & key elevations)
                if az_deg % 8 == 0 and tan_e in (-0.30, -0.15, 0.0, +0.15):
                    lit_ct, shd_ct = [], []
                    lit_pt, shd_pt = [], []
                    for (r1, c1, ch, pt_ch), (s0, y0) in zip(left_cells_all, left_sy):
                        x0, z0 = prof.fn_xz(s0)
                        blk = blocked_by_wood(x0, y0, z0, ux, tan_e, uz)
                        if not blk:
                            for t_h, _ in h_cache[round(s0, 7)]:
                                if 0.0 <= y0 + t_h * tan_e <= SCREEN_H:
                                    blk = True
                                    break
                        if "A" <= ch <= "Z":
                            (shd_ct if blk else lit_ct).append(ch)
                        if pt_ch is not None:
                            (shd_pt if blk else lit_pt).append(pt_ch)

                    lit_tab, shd_tab = [], []
                    for (_, _, ch), (s0, y0) in zip(right_cells_all, right_sy):
                        blk = False
                        for t_h, _ in h_cache[round(s0, 7)]:
                            if 0.0 <= y0 + t_h * tan_e <= SCREEN_H:
                                blk = True
                                break
                        (shd_tab if blk else lit_tab).append(ch)

                    for s_arr, s_tag in (
                        (lit_ct, "lit_left_ct"),
                        (shd_ct, "shd_left_ct"),
                        (lit_pt, "lit_k123_pt"),
                        (shd_pt, "shd_k123_pt"),
                        (lit_tab, "lit_right_tab"),
                        (shd_tab, "shd_right_tab"),
                    ):
                        if 97 <= len(s_arr) <= 860:
                            s_txt = "".join(s_arr)
                            sieved_streams.setdefault(
                                s_txt, f"M4_sieve_{s_tag}|{prof.name}|az{az_deg}|el{tan_e:+.2f}|len={len(s_txt)}"
                            )

    return {
        "sieved_streams": sieved_streams,
        "k4_shadow_masks": k4_shadow_masks,
    }


if __name__ == "__main__":
    import time

    t0 = time.time()
    m1 = build_mechanism_1_ray_banks()
    t1 = time.time()
    print(
        f"M1 full_templates={len(m1['full_templates'])}, "
        f"partial_templates={len(m1['partial_templates'])} in {t1 - t0:.2f}s"
    )
    m3 = build_mechanism_3_cylinder_wrap_bank()
    t2 = time.time()
    print(f"M3 cylinder_wrap_templates={len(m3)} in {t2 - t1:.2f}s")
    m4 = build_mechanism_4_sieve_and_masks()
    t3 = time.time()
    tot_win = sum(len(s) - 96 for s in m4["sieved_streams"])
    print(
        f"M4 sieved_streams={len(m4['sieved_streams'])} (windows={tot_win}), "
        f"k4_shadow_masks={len(m4['k4_shadow_masks'])} in {t3 - t2:.2f}s"
    )

