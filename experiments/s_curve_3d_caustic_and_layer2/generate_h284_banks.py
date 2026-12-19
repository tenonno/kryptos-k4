"""Generate 3D Specular-Caustic Key/Order Banks, Langley Diurnal Time-Varying Solar Key Banks,
and Core 3D Visual Layer Permutations (`X LAYER TWO`) for H284.
"""

from __future__ import annotations

import math
from typing import Any

from k4.data import STD_ALPHABET
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS
from experiments.s_curve_3d_optics_exact.sculpture_3d_geom import (
    CHORD_W,
    K4_CELLS_1BASED,
    SCREEN_H,
    PanelLayoutConfig,
    build_all_curve_profiles,
    cell_s_y,
    lookup_nearest_cell_on_sheet,
)
from experiments.s_curve_3d_optics_exact.generate_3d_banks import (
    _all_horiz_curve_hits,
    _encode_sheet_char,
    build_mechanism_4_sieve_and_masks,
)

LANGLEY_LAT_RAD = math.radians(38.95225)


def _curve_unit_normal(fn_xz, s: float, eps: float = 1e-4) -> tuple[float, float]:
    sa = max(0.0, s - eps)
    sb = min(1.0, s + eps)
    xa, za = fn_xz(sa)
    xb, zb = fn_xz(sb)
    tx, tz = xb - xa, zb - za
    nrm = math.hypot(tx, tz)
    if nrm < 1e-12:
        return (0.0, 1.0)
    return (-tz / nrm, tx / nrm)


def _reflect_horiz(ux: float, uz: float, nx: float, nz: float) -> tuple[float, float]:
    dot = ux * nx + uz * nz
    return (ux - 2.0 * dot * nx, uz - 2.0 * dot * nz)


def _invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for idx, val in enumerate(p):
        inv[val] = idx
    return tuple(inv)


def build_mechanism_a_caustic_banks() -> dict[str, Any]:
    """Generate Mechanism A1 (3D concave-copper specular caustic keys) and A2 (caustic ground permutations)."""
    profiles = [
        p
        for p in build_all_curve_profiles()
        if p.kind != "sine" or p.name in ("sine_12", "sine_16", "sine_28")
    ]
    layouts = [
        PanelLayoutConfig(mirror_seam=ms, justified=ju, midline_gap=0.0)
        for ms in (True, False)
        for ju in (True, False)
    ]

    caustic_full_keys: dict[bytes, str] = {}
    caustic_partial_keys: dict[bytes, str] = {}
    caustic_perms: dict[tuple[int, ...], str] = {}

    az_list = [math.radians(deg) for deg in range(0, 360, 4)]
    tan_els = [-0.60, -0.35, -0.18, -0.06, 0.0, +0.08, +0.22, +0.45]

    for cfg in layouts:
        k4_sy = [cell_s_y(cfg, True, r, c) for r, c in K4_CELLS_1BASED]
        uniq_s0 = sorted({round(s, 9): s for s, _ in k4_sy}.items())
        s0_keys = [k for k, _ in uniq_s0]
        s0_vals = dict(uniq_s0)
        k4_s_keys = [round(s, 9) for s, _ in k4_sy]

        for prof in profiles:
            n_samp = 280
            ss = [i / n_samp for i in range(n_samp + 1)]
            pts = [prof.fn_xz(s) for s in ss]
            xs = [p[0] for p in pts]
            zs = [p[1] for p in pts]

            norms_s0 = {sk: _curve_unit_normal(prof.fn_xz, s0_vals[sk]) for sk in s0_keys}

            # Sample 120 reflection points on Right Tableau s in [0.515, 0.980] for reverse caustic (Tableau mirror -> K4)
            tab_samples = [0.515 + 0.465 * (k / 119.0) for k in range(120)]
            tab_xz = [prof.fn_xz(s) for s in tab_samples]
            tab_nrm = [_curve_unit_normal(prof.fn_xz, s) for s in tab_samples]
            k4_xz_by_sk = {sk: prof.fn_xz(s0_vals[sk]) for sk in s0_keys}

            # A1-fwd: Incident beam (ux, uz) reflects specularly at K4 surface normal -> hits Right Tableau / Left K1..K3
            for az_i, az in enumerate(az_list):
                ux, uz = math.cos(az), math.sin(az)
                refl_hits_by_sk = {}
                for sk in s0_keys:
                    nx, nz = norms_s0[sk]
                    rx, rz = _reflect_horiz(ux, uz, nx, nz)
                    refl_hits_by_sk[sk] = _all_horiz_curve_hits(
                        xs, zs, ss, prof.fn_xz, s0_vals[sk], rx, rz
                    )
                if any(refl_hits_by_sk.values()):
                    for tan_e in tan_els:
                        arr = bytearray(97)
                        ene_h, bc_h, tot_h = 0, 0, 0
                        for idx in range(97):
                            y0 = k4_sy[idx][1]
                            code = 255
                            for t_h, s_h in refl_hits_by_sk[k4_s_keys[idx]]:
                                yh = y0 + t_h * tan_e
                                if 0.0 <= yh <= SCREEN_H:
                                    cell = lookup_nearest_cell_on_sheet(cfg, s_h, yh)
                                    if cell is not None and not (
                                        cell[0] and (cell[1], cell[2]) == K4_CELLS_1BASED[idx]
                                    ):
                                        code = _encode_sheet_char(*cell)
                                        break
                            arr[idx] = code
                            if code != 255:
                                tot_h += 1
                                if 21 <= idx < 34:
                                    ene_h += 1
                                elif 63 <= idx < 74:
                                    bc_h += 1
                        bk = bytes(arr)
                        lbl = f"A1_fwd_spec|{cfg.label}|{prof.name}|az{az_i*4}|el{tan_e:+.2f}"
                        if tot_h == 97:
                            caustic_full_keys.setdefault(bk, lbl)
                        elif ene_h >= 8 and bc_h >= 7 and (ene_h + bc_h) >= 16:
                            caustic_partial_keys.setdefault(bk, lbl)

                # A1-rev: Concave Right Tableau mirror reflects parallel beam (ux, uz) THROUGH CAUSTIC onto K4!
                # At Tableau point s_T, reflected ray goes along (rx_T, rz_T). It passes through K4 point (x_K, z_K)
                # iff cross_product((x_K - x_T, z_K - z_T), (rx_T, rz_T)) == 0 and dot > 0!
                # Because of the cylindrical caustic, up to 2 distinct Tableau branches (branch 0 = nearest, branch 1 = farthest) hit K4!
                if az_i % 2 == 0:
                    refl_T = [_reflect_horiz(ux, uz, nx, nz) for nx, nz in tab_nrm]
                    caustic_branches_by_sk: dict[float, list[tuple[float, float]]] = {}
                    for sk in s0_keys:
                        xk, zk = k4_xz_by_sk[sk]
                        br: list[tuple[float, float]] = []
                        prev_f = None
                        for k_t in range(len(tab_samples)):
                            xt, zt = tab_xz[k_t]
                            rxt, rzt = refl_T[k_t]
                            f_val = (xk - xt) * rzt - (zk - zt) * rxt
                            if prev_f is not None and prev_f * f_val <= 0.0:
                                frac = abs(prev_f) / max(abs(prev_f - f_val), 1e-12)
                                st_hit = tab_samples[k_t - 1] + frac * (tab_samples[k_t] - tab_samples[k_t - 1])
                                xth, zth = prof.fn_xz(st_hit)
                                nxth, nzth = _curve_unit_normal(prof.fn_xz, st_hit)
                                rxth, rzth = _reflect_horiz(ux, uz, nxth, nzth)
                                dist_t = (xk - xth) * rxth + (zk - zth) * rzth
                                if dist_t > 0.05:
                                    br.append((dist_t, st_hit))
                            prev_f = f_val
                        br.sort(key=lambda item: item[0])
                        caustic_branches_by_sk[sk] = br

                    for br_idx in (0, 1):
                        if not any(len(v) > br_idx for v in caustic_branches_by_sk.values()):
                            continue
                        for tan_e in (-0.35, -0.15, 0.0, +0.15, +0.35):
                            arr = bytearray(97)
                            ene_h, bc_h, tot_h = 0, 0, 0
                            for idx in range(97):
                                br_list = caustic_branches_by_sk[k4_s_keys[idx]]
                                code = 255
                                if len(br_list) > br_idx:
                                    dist_t, st_hit = br_list[br_idx]
                                    # Ray went from Tableau (y_T) -> K4 (y0) with vertical slope tan_e: y0 = y_T + dist_t * tan_e => y_T = y0 - dist_t * tan_e
                                    yt = k4_sy[idx][1] - dist_t * tan_e
                                    cell = lookup_nearest_cell_on_sheet(cfg, st_hit, yt)
                                    if cell is not None:
                                        code = _encode_sheet_char(*cell)
                                arr[idx] = code
                                if code != 255:
                                    tot_h += 1
                                    if 21 <= idx < 34:
                                        ene_h += 1
                                    elif 63 <= idx < 74:
                                        bc_h += 1
                            bk = bytes(arr)
                            lbl = f"A1_rev_caustic_b{br_idx}|{cfg.label}|{prof.name}|az{az_i*4}|el{tan_e:+.2f}"
                            if tot_h == 97:
                                caustic_full_keys.setdefault(bk, lbl)
                            elif ene_h >= 8 and bc_h >= 7 and (ene_h + bc_h) >= 16:
                                caustic_partial_keys.setdefault(bk, lbl)

            # A2: Caustic Focal-Crossing Ground & White-Stone Projection Permutations!
            # Only depends on K4's 3D coordinates on the Left Lobe (run on mirror_just layout across all distinct left-lobe shapes)
            if cfg.mirror_seam and cfg.justified and prof.name in (
                "two_arc_30_30",
                "two_arc_60_60",
                "two_arc_90_90",
                "two_arc_120_120",
                "two_arc_150_150",
                "sine_16",
                "scroll_tapered",
            ):
                k4_3d = []
                k4_nrm = []
                for s0, y0 in k4_sy:
                    x0, z0 = prof.fn_xz(s0)
                    k4_3d.append((x0, y0, z0))
                    k4_nrm.append(_curve_unit_normal(prof.fn_xz, s0))

                # Downward slopes |tan_el| spanning [0.03, 1.20] so throw D_i = (y_i - y_plane)/|tan_el|
                # straddles the cylindrical caustic focal line R/2 (~0.9m to 2.8m), causing upper K4 rows
                # to cross & invert through the caustic while lower K4 rows remain pre-caustic!
                inv_slopes = [0.4, 0.8, 1.4, 2.2, 3.2, 4.5, 6.5, 9.5, 14.0, 22.0]
                y_planes = [0.0, -0.25]  # courtyard ground y=0 and sunken/elevated offset
                psi_reads = [math.radians(d) for d in range(0, 180, 5)]

                for az_deg in range(0, 360, 6):
                    az = math.radians(az_deg)
                    ux, uz = math.cos(az), math.sin(az)
                    refls = [_reflect_horiz(ux, uz, nx, nz) for nx, nz in k4_nrm]
                    for y_pl in y_planes:
                        for inv_sl in inv_slopes:
                            spots_xz = []
                            for idx in range(97):
                                x0, y0, z0 = k4_3d[idx]
                                rx, rz = refls[idx]
                                throw = (y0 - y_pl) * inv_sl
                                spots_xz.append((x0 + throw * rx, z0 + throw * rz))
                            for psi_i, psi in enumerate(psi_reads):
                                cp, sp = math.cos(psi), math.sin(psi)
                                ord_f = tuple(
                                    sorted(
                                        range(97),
                                        key=lambda i: (
                                            round(spots_xz[i][0] * cp + spots_xz[i][1] * sp, 9),
                                            i,
                                        ),
                                    )
                                )
                                ord_r = ord_f[::-1]
                                tag = f"A2_caustic_proj|{prof.name}|az{az_deg}|thr{inv_sl:.1f}|y{y_pl:.2f}|psi{psi_i*5}"
                                caustic_perms.setdefault(ord_f, tag)
                                caustic_perms.setdefault(ord_r, tag + "|rev")
                                caustic_perms.setdefault(_invert_perm(ord_f), tag + "|inv")
                                caustic_perms.setdefault(_invert_perm(ord_r), tag + "|rev_inv")

    return {
        "caustic_full_keys": caustic_full_keys,
        "caustic_partial_keys": caustic_partial_keys,
        "caustic_perms": caustic_perms,
    }


def _langley_sun_dir_local(
    decl_rad: float, solar_hour: float, screen_yaw_deg: float, nhb_bounce: bool
) -> tuple[float, float, float] | None:
    """Return unit 3D ray vector (dx, dy, dz) in sculpture local frame (dy < 0 when sun is above horizon)."""
    hra = math.radians(15.0 * (solar_hour - 12.0))
    sin_el = (
        math.sin(LANGLEY_LAT_RAD) * math.sin(decl_rad)
        + math.cos(LANGLEY_LAT_RAD) * math.cos(decl_rad) * math.cos(hra)
    )
    if sin_el <= 0.015:
        return None
    el = math.asin(min(1.0, max(-1.0, sin_el)))
    cos_el = math.cos(el)
    cos_az = (sin_el * math.sin(LANGLEY_LAT_RAD) - math.sin(decl_rad))
    # Standard formula: cos(az_from_north) = (sin(decl) - sin(lat)*sin(el)) / (cos(lat)*cos(el))
    cos_az = (math.sin(decl_rad) - math.sin(LANGLEY_LAT_RAD) * sin_el) / max(
        math.cos(LANGLEY_LAT_RAD) * cos_el, 1e-6
    )
    az = math.acos(min(1.0, max(-1.0, cos_az)))
    if hra > 0.0:
        az = 2.0 * math.pi - az

    # Vector pointing FROM sun TOWARD scene in world frame (+X=East, -Z=North, +Z=South):
    dx_w = -math.sin(az) * cos_el
    dy_w = -sin_el
    dz_w = math.cos(az) * cos_el

    if nhb_bounce:
        # NHB glass facade east-northeast of courtyard (normal ~ (-0.88, 0, 0.47))
        nx_w, nz_w = -0.882, 0.471
        dot = dx_w * nx_w + dz_w * nz_w
        dx_w -= 2.0 * dot * nx_w
        dz_w -= 2.0 * dot * nz_w

    # Rotate into sculpture local frame by -screen_yaw_deg around Y
    yr = math.radians(-screen_yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    dx_l = dx_w * cy + dz_w * sy
    dz_l = -dx_w * sy + dz_w * cy
    return (dx_l, dy_w, dz_l)


def build_mechanism_b_diurnal_time_varying_keys() -> dict[bytes, str]:
    """Generate Mechanism B1 (terminator-crossing instant keys) & B2 (equal-time-step diurnal sweep keys)."""
    dynamic_keys: dict[bytes, str] = {}
    cfg = PanelLayoutConfig(mirror_seam=True, justified=True, midline_gap=0.0)
    k4_sy = [cell_s_y(cfg, True, r, c) for r, c in K4_CELLS_1BASED]

    rep_profiles = [
        p
        for p in build_all_curve_profiles()
        if p.name in ("two_arc_90_90", "two_arc_120_120", "sine_16", "scroll_tapered")
    ]

    # 25 declinations spanning [-23.44, +23.44] deg + exact historical dates:
    # Nov 3 (Dedication, DOY 307 -> -15.95 deg), Nov 9 (Berlin Wall, DOY 313 -> -17.65 deg), Oct 18 (Dunin, DOY 291 -> -10.80 deg)
    decl_degs = sorted(
        {
            round(d, 2)
            for d in (
                [-23.44 + k * (46.88 / 20.0) for k in range(21)]
                + [-15.95, -17.65, -10.80, 0.0]
            )
        }
    )
    yaws_b1 = [-60 + 5 * k for k in range(25)]
    yaws_b2 = [-60 + 10 * k for k in range(13)]

    for prof in rep_profiles:
        n_samp = 200
        ss = [i / n_samp for i in range(n_samp + 1)]
        pts = [prof.fn_xz(s) for s in ss]
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        k4_xz = [prof.fn_xz(s0) for s0, _ in k4_sy]
        k4_nrm = [_curve_unit_normal(prof.fn_xz, s0) for s0, _ in k4_sy]
        xw0, zw0 = prof.fn_xz(0.0)
        wood_x, wood_z, wood_r = xw0 - 0.10, zw0 + 0.04, 0.37

        # B1: Terminator-crossing instant keys!
        # Sweep solar hour t in [6.0, 18.0] in 6-minute steps (121 steps); record the exact transition instant
        # t_*(i) where each K4 cell i crosses:
        #   (1) curved-lobe normal grazing terminator n(s_i) . d_sun(t) == 0, OR
        #   (2) petrified-wood shadow edge
        # and read the Tableau coordinate mapped by the sun's azimuth/elevation & cross-lobe ray at t_*(i)!
        hours_grid = [6.0 + 0.10 * k for k in range(121)]
        for decl_d in decl_degs:
            decl_r = math.radians(decl_d)
            for yaw in yaws_b1:
                for nhb in (False, True):
                    if nhb and (yaw % 10 != 0):
                        continue
                    sun_seq = [
                        (h, _langley_sun_dir_local(decl_r, h, yaw, nhb)) for h in hours_grid
                    ]
                    sun_seq = [(h, d) for h, d in sun_seq if d is not None]
                    if len(sun_seq) < 12:
                        continue

                    # Grazing normal terminator crossing instant per K4 cell i
                    arr_graz = bytearray(97)
                    for idx in range(97):
                        nx, nz = k4_nrm[idx]
                        best_d = sun_seq[len(sun_seq) // 2][1]
                        prev_dot = None
                        for _, d_vec in sun_seq:
                            dot = nx * d_vec[0] + nz * d_vec[2]
                            if prev_dot is not None and prev_dot * dot <= 0.0:
                                best_d = d_vec
                                break
                            prev_dot = dot
                        # Map sun direction best_d + cell coordinates (s_i, y_i) onto Right Tableau!
                        dx, dy, dz = best_d
                        hz = max(math.hypot(dx, dz), 1e-6)
                        # Try direct cross-lobe ray first; fallback to cylindrical solar-azimuth tableau projection!
                        hits = _all_horiz_curve_hits(
                            xs, zs, ss, prof.fn_xz, k4_sy[idx][0], dx / hz, dz / hz
                        )
                        code = 255
                        for t_h, s_h in hits:
                            yh = k4_sy[idx][1] + t_h * (dy / hz)
                            cell = lookup_nearest_cell_on_sheet(cfg, s_h, yh)
                            if cell is not None and not cell[0]:
                                code = _encode_sheet_char(*cell)
                                break
                        if code == 255:
                            az_loc = (math.atan2(dz, dx) / (2.0 * math.pi)) % 1.0
                            s_tab = 0.515 + ((k4_sy[idx][0] - 0.020 + az_loc * 0.465) % 0.465)
                            y_tab = (k4_sy[idx][1] + SCREEN_H * (dy / hz)) % SCREEN_H
                            cell = lookup_nearest_cell_on_sheet(cfg, s_tab, y_tab)
                            code = _encode_sheet_char(*cell) if cell is not None else 0
                        arr_graz[idx] = code
                    dynamic_keys.setdefault(
                        bytes(arr_graz),
                        f"B1_graz_term|{prof.name}|decl={decl_d:+.1f}|yaw={yaw}|nhb={int(nhb)}",
                    )

                    # Petrified-wood shadow-edge crossing instant per K4 cell i
                    arr_wood = bytearray(97)
                    for idx in range(97):
                        x0, z0 = k4_xz[idx]
                        fx, fz = x0 - wood_x, z0 - wood_z
                        best_d = sun_seq[0][1]
                        prev_blk = None
                        for _, d_vec in sun_seq:
                            dx, dy, dz = d_vec
                            hz = max(math.hypot(dx, dz), 1e-6)
                            ux, uz = -dx / hz, -dz / hz  # vector toward sun!
                            b_c = fx * ux + fz * uz
                            c_c = fx * fx + fz * fz - wood_r * wood_r
                            disc = b_c * b_c - c_c
                            blk = disc >= 0.0 and (-b_c + math.sqrt(max(0.0, disc))) > 0.02
                            if prev_blk is not None and blk != prev_blk:
                                best_d = d_vec
                                break
                            prev_blk = blk
                        dx, dy, dz = best_d
                        hz = max(math.hypot(dx, dz), 1e-6)
                        az_loc = (math.atan2(dz, dx) / (2.0 * math.pi)) % 1.0
                        s_tab = 0.515 + ((k4_sy[idx][0] - 0.020 + az_loc * 0.465) % 0.465)
                        y_tab = (k4_sy[idx][1] + SCREEN_H * (dy / hz)) % SCREEN_H
                        cell = lookup_nearest_cell_on_sheet(cfg, s_tab, y_tab)
                        arr_wood[idx] = _encode_sheet_char(*cell) if cell is not None else 0
                    dynamic_keys.setdefault(
                        bytes(arr_wood),
                        f"B1_wood_term|{prof.name}|decl={decl_d:+.1f}|yaw={yaw}|nhb={int(nhb)}",
                    )

        # B2: Equal-time-step diurnal sweep dynamic keys (t_i = t_0 + i * dt)!
        if prof.name in ("two_arc_90_90", "sine_16"):
            t0_list = [6.5 + 0.5 * k for k in range(21)]  # 6:30 to 16:30 every 30 min
            dt_mins = [-5.0, -4.0, -2.0, -1.0, +1.0, +2.0, +4.0, +5.0]
            for decl_d in decl_degs[::2]:
                decl_r = math.radians(decl_d)
                for yaw in yaws_b2:
                    for t0_h in t0_list:
                        for dt_m in dt_mins:
                            dt_h = dt_m / 60.0
                            # Check endpoints above horizon
                            d_start = _langley_sun_dir_local(decl_r, t0_h, yaw, False)
                            d_end = _langley_sun_dir_local(decl_r, t0_h + 96 * dt_h, yaw, False)
                            if d_start is None or d_end is None:
                                continue
                            arr = bytearray(97)
                            ok = True
                            for idx in range(97):
                                dv = _langley_sun_dir_local(decl_r, t0_h + idx * dt_h, yaw, False)
                                if dv is None:
                                    ok = False
                                    break
                                dx, dy, dz = dv
                                hz = max(math.hypot(dx, dz), 1e-6)
                                az_loc = (math.atan2(dz, dx) / (2.0 * math.pi)) % 1.0
                                s_tab = 0.515 + ((k4_sy[idx][0] - 0.020 + az_loc * 0.465) % 0.465)
                                y_tab = (k4_sy[idx][1] + SCREEN_H * (dy / hz)) % SCREEN_H
                                cell = lookup_nearest_cell_on_sheet(cfg, s_tab, y_tab)
                                arr[idx] = _encode_sheet_char(*cell) if cell is not None else 0
                            if ok:
                                dynamic_keys.setdefault(
                                    bytes(arr),
                                    f"B2_sweep|{prof.name}|decl={decl_d:+.1f}|yaw={yaw}|t0={t0_h:.2f}|dt={dt_m:+.0f}m",
                                )

    return dynamic_keys


def build_mechanism_c_3d_visual_taus(
    caustic_perms: dict[tuple[int, ...], str],
) -> list[tuple[str, list[int]]]:
    """Build deduplicated core bank of ~360 3D Visual Layer permutations `tau` (`out[tau[u]] = in[u]`)
    for Mechanism C (`X LAYER TWO`: Sanborn 3D Visual Layer x Scheidt Matrix Layer).
    """
    identity = tuple(range(97))
    seen: dict[tuple[int, ...], str] = {}

    def add_tau(p: tuple[int, ...], label: str) -> None:
        if p != identity and p not in seen:
            seen[p] = label

    cfg = PanelLayoutConfig(mirror_seam=True, justified=True, midline_gap=0.0)
    k4_sy = [cell_s_y(cfg, True, r, c) for r, c in K4_CELLS_1BASED]

    # 1. All 120 exact circular-arc pure horizontal V-fold grazing shadow orders!
    # On two_arc_90_90, the 31 columns have 60 exact angular sectors in [0, pi)
    prof_90 = [p for p in build_all_curve_profiles() if p.name == "two_arc_90_90"][0]
    k4_xz_90 = [prof_90.fn_xz(s0) for s0, _ in k4_sy]
    crit_psi = {0.0, math.pi}
    for i in range(97):
        for j in range(i + 1, 97):
            if abs(k4_sy[i][1] - k4_sy[j][1]) < 1e-9:
                dx = k4_xz_90[i][0] - k4_xz_90[j][0]
                dz = k4_xz_90[i][1] - k4_xz_90[j][1]
                crit_psi.add(round(math.atan2(-dx, dz) % math.pi, 10))
    s_psi = sorted(crit_psi)
    for k in range(len(s_psi) - 1):
        psi = 0.5 * (s_psi[k] + s_psi[k + 1])
        cp, sp = math.cos(psi), math.sin(psi)
        # Natural top-to-bottom within folded column band (beta = -1e-3) and bottom-to-top (beta = +1e-3)
        for b_tag, bv in (("tb", -0.02), ("bt", +0.02)):
            ord_f = tuple(
                sorted(range(97), key=lambda i: (k4_xz_90[i][0] * cp + k4_xz_90[i][1] * sp + bv * k4_sy[i][1]))
            )
            add_tau(ord_f, f"vfold_circ_s{k}_{b_tag}_fwd")
            add_tau(_invert_perm(ord_f), f"vfold_circ_s{k}_{b_tag}_inv")
            if len(seen) >= 140:
                break
        if len(seen) >= 140:
            break

    # 2. Inclined V-fold 3D shadow-ribbon orders across circular, sine, and tapered-scroll lobes (~80 orders)
    for p_name in ("two_arc_90_90", "two_arc_150_150", "sine_16", "scroll_tapered"):
        prof = [p for p in build_all_curve_profiles() if p.name == p_name][0]
        k4_xz = [prof.fn_xz(s0) for s0, _ in k4_sy]
        for deg in range(15, 180, 30):
            psi = math.radians(deg)
            cp, sp = math.cos(psi), math.sin(psi)
            for bv in (-0.35, -0.15, +0.15, +0.35):
                ord_f = tuple(
                    sorted(range(97), key=lambda i: (k4_xz[i][0] * cp + k4_xz[i][1] * sp + bv * k4_sy[i][1]))
                )
                add_tau(ord_f, f"vfold_incl_{p_name}_d{deg}_b{bv:+.2f}_fwd")
                add_tau(_invert_perm(ord_f), f"vfold_incl_{p_name}_d{deg}_b{bv:+.2f}_inv")
                if len(seen) >= 220:
                    break
            if len(seen) >= 220:
                break
        if len(seen) >= 220:
            break

    # 3. 3D Specular-Caustic row-inverting projection orders from Mechanism A2 (~70 orders)
    caustic_items = list(caustic_perms.items())
    step_c = max(1, len(caustic_items) // 75)
    for idx_c in range(0, len(caustic_items), step_c):
        p_tup, tag = caustic_items[idx_c]
        clean_tag = tag.replace("|", "_").replace("=", "")
        add_tau(p_tup, f"caustic_{idx_c}_{clean_tag[:36]}")
        if len(seen) >= 290:
            break

    # 4. 3D Shadow-Boundary 2-Channel Grille orders (petrified wood & opposite S-lobe masks, ~70 orders)
    m4_masks = build_mechanism_4_sieve_and_masks()["k4_shadow_masks"]
    mask_items = sorted(m4_masks.items(), key=lambda x: x[0])
    step_m = max(1, len(mask_items) // 36)
    for idx_m in range(0, len(mask_items), step_m):
        m_int, _ = mask_items[idx_m]
        lit = [i for i in range(97) if (m_int >> i) & 1]
        shd = [i for i in range(97) if not ((m_int >> i) & 1)]
        p1 = tuple(lit + shd)
        p2 = _invert_perm(p1)
        add_tau(p1, f"grille3d_m{idx_m}_fwd")
        add_tau(p2, f"grille3d_m{idx_m}_inv")
        if len(seen) >= 360:
            break

    return [(lbl, list(p)) for p, lbl in seen.items()]


if __name__ == "__main__":
    import time

    t0 = time.time()
    ma = build_mechanism_a_caustic_banks()
    t1 = time.time()
    print(
        f"Mechanism A: full_keys={len(ma['caustic_full_keys'])}, "
        f"partial_keys={len(ma['caustic_partial_keys'])}, "
        f"caustic_perms={len(ma['caustic_perms'])} in {t1 - t0:.2f}s"
    )
    mb = build_mechanism_b_diurnal_time_varying_keys()
    t2 = time.time()
    print(f"Mechanism B: dynamic_solar_keys={len(mb)} in {t2 - t1:.2f}s")
    mc = build_mechanism_c_3d_visual_taus(ma["caustic_perms"])
    t3 = time.time()
    print(f"Mechanism C: visual_3d_taus={len(mc)} in {t3 - t2:.2f}s")
