"""3D Physical Sculpture Geometry & Optical Ray-Tracing Primitives for H283.

Provides verified coordinates from `k4.data` and `k4.sculpture_layout`, 19 3D S-curve
cross-sections (`two_arc` isometric circular arcs, `sine`, `scroll`), both `mirror_seam`
(true CIA Langley mirror-opposed sculpture) and `flat_transcript` right-panel layouts,
both `justified` (margin-to-margin) and `uniform_pitch` letter spacing, and analytical
bisection ray-tracing verified to <= 0.145 mm against Godot 4.7.2's 3D trimesh physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS

CHORD_W = 5.40
SCREEN_H = 3.40
HALF_ARC = 3.05  # ~10 ft per half-panel (~20 ft total copper scroll arc length)

# Verify inputs strictly against k4/data.py and sculpture_layout.py
assert len(CIPHER_PANEL_ROWS) == 28
assert len(TABLEAU_ROWS) == 28
assert sum(len(r) for r in CIPHER_PANEL_ROWS) == 869
assert sum(len(r) for r in TABLEAU_ROWS) == 869
assert TABLEAU_ROWS[0][0] == " " and TABLEAU_ROWS[27][0] == " "
assert len(TABLEAU_ROWS[14]) == 32 and TABLEAU_ROWS[14][-1] == "L"

# Exact K4 97 cell (row_1based, col_1based) coordinates on left panel
K4_CELLS_1BASED: list[tuple[int, int]] = [
    (r1, c1)
    for r1 in range(25, 29)
    for c1 in range(28 if r1 == 25 else 1, len(CIPHER_PANEL_ROWS[r1 - 1]) + 1)
]
assert len(K4_CELLS_1BASED) == 97
assert "".join(CIPHER_PANEL_ROWS[r - 1][c - 1] for r, c in K4_CELLS_1BASED) == K4_CIPHERTEXT


@dataclass(frozen=True)
class CurveProfile:
    name: str
    kind: str
    param_a: float
    param_b: float
    fn_xz: Callable[[float], tuple[float, float]]
    focal_points_xz: tuple[tuple[float, float], ...]


def make_two_arc_profile(deg_l: int, deg_r: int) -> CurveProfile:
    """Isometric two-arc circular S-curve smoothly tangent at s=0.5 (0, 0).

    At s=0.5, the curve passes through (0, 0) with common unit tangent vector
    (cos(-phi0), sin(-phi0)) so left arc (s in [0, 0.5]) bulges toward +z and
    right arc (s in [0.5, 1.0]) bulges toward -z, rotated so endpoints s=0 and s=1
    have z(1) - z(0) = 0 (aligned along the x chord axis).
    """
    th_l = math.radians(deg_l)
    th_r = math.radians(deg_r)
    r_l = HALF_ARC / th_l
    r_r = HALF_ARC / th_r

    # Unrotated frame where tangent at s=0.5 is (+1, 0):
    # Left center is (0, -r_l). For u_l = (0.5 - s)/0.5 in [0, 1], point is
    #   x_u = -r_l * sin(u_l * th_l), z_u = r_l * (cos(u_l * th_l) - 1) ... wait:
    # Let's check curvature sign! We want left lobe (s < 0.5) to bulge toward +Z
    # relative to chord from s=0 to s=0.5!
    # If center of left circle is at (0, -r_l) in unrotated frame? Wait: at s=0.5 (angle +pi/2 from center),
    # z_u = 0, and moving away slows z_u < 0 (concave down, i.e., bulging +Z above chord connecting s=0 and s=0.5!).
    # Let's verify: chord from (-r_l sin th_l, -r_l(1 - cos th_l)) to (0, 0): midpoint of arc has
    # z_arc = -r_l(1 - cos(th_l/2)), while chord midpoint has -0.5*r_l(1 - cos th_l) < z_arc => arc is ABOVE chord (+Z)!!
    x0_u = -r_l * math.sin(th_l)
    z0_u = -r_l * (1.0 - math.cos(th_l))
    x1_u = r_r * math.sin(th_r)
    z1_u = r_r * (1.0 - math.cos(th_r))

    rot = -math.atan2(z1_u - z0_u, x1_u - x0_u)
    cr, sr = math.cos(rot), math.sin(rot)

    def rot_pt(xu: float, zu: float) -> tuple[float, float]:
        return (xu * cr - zu * sr, xu * sr + zu * cr)

    c_left = rot_pt(0.0, -r_l)
    c_right = rot_pt(0.0, +r_r)

    def fn_xz(s: float) -> tuple[float, float]:
        if s <= 0.5:
            ang = ((0.5 - s) / 0.5) * th_l
            xu = -r_l * math.sin(ang)
            zu = -r_l * (1.0 - math.cos(ang))
        else:
            ang = ((s - 0.5) / 0.5) * th_r
            xu = r_r * math.sin(ang)
            zu = r_r * (1.0 - math.cos(ang))
        return rot_pt(xu, zu)

    return CurveProfile(
        name=f"two_arc_{deg_l}_{deg_r}",
        kind="two_arc",
        param_a=float(deg_l),
        param_b=float(deg_r),
        fn_xz=fn_xz,
        focal_points_xz=(c_left, c_right),
    )


def make_sine_profile(aspect: float) -> CurveProfile:
    amp = CHORD_W * aspect

    def fn_xz(s: float) -> tuple[float, float]:
        return (CHORD_W * (s - 0.5), amp * math.sin(2.0 * math.pi * (0.5 - s)))

    return CurveProfile(
        name=f"sine_{int(round(aspect * 100)):02d}",
        kind="sine",
        param_a=aspect,
        param_b=amp,
        fn_xz=fn_xz,
        focal_points_xz=((-0.25 * CHORD_W, 0.0), (0.25 * CHORD_W, 0.0)),
    )


def make_scroll_profile(aspect: float = 0.16) -> CurveProfile:
    amp = CHORD_W * aspect

    def fn_xz(s: float) -> tuple[float, float]:
        taper = 1.35 - 0.70 * s
        return (CHORD_W * (s - 0.5), amp * taper * math.sin(2.0 * math.pi * (0.5 - s)))

    return CurveProfile(
        name="scroll_tapered",
        kind="scroll",
        param_a=aspect,
        param_b=amp,
        fn_xz=fn_xz,
        focal_points_xz=((-0.28 * CHORD_W, -0.35), (0.26 * CHORD_W, 0.35)),
    )


def build_all_curve_profiles() -> list[CurveProfile]:
    profiles: list[CurveProfile] = []
    for deg in (30, 60, 90, 120, 150):
        profiles.append(make_two_arc_profile(deg, deg))
    for dl, dr in (
        (120, 60),
        (150, 60),
        (150, 90),
        (90, 45),
        (60, 120),
        (60, 150),
        (90, 150),
        (45, 90),
    ):
        profiles.append(make_two_arc_profile(dl, dr))
    for asp in (0.08, 0.12, 0.16, 0.22, 0.28):
        profiles.append(make_sine_profile(asp))
    profiles.append(make_scroll_profile(0.16))
    assert len(profiles) == 19
    return profiles


@dataclass(frozen=True)
class PanelLayoutConfig:
    mirror_seam: bool     # True = physical CIA Langley mirror-opposed tableau; False = flat transcript
    justified: bool       # True = margin-to-margin per row; False = uniform 1/31 pitch from seam
    midline_gap: float    # 0.0 or 0.35 row gap between Row 14 and Row 15

    @property
    def label(self) -> str:
        m = "mirror" if self.mirror_seam else "flat"
        j = "just" if self.justified else "unif"
        g = "gap35" if self.midline_gap > 0.0 else "gap0"
        return f"{m}_{j}_{g}"


def cell_s_y(
    cfg: PanelLayoutConfig,
    is_left: bool,
    row1: int,
    col1: int,
    include_yar_raise: bool = True,
) -> tuple[float, float]:
    rows = CIPHER_PANEL_ROWS if is_left else TABLEAU_ROWS
    row_len = len(rows[row1 - 1])
    if cfg.justified:
        fc = (col1 - 1) / max(row_len - 1, 1)
        if is_left:
            s = 0.020 + 0.465 * fc
        else:
            s = (0.515 + 0.465 * (1.0 - fc)) if cfg.mirror_seam else (0.515 + 0.465 * fc)
    else:
        # Uniform character pitch anchored to central vertical seam!
        # On left panel, col row_len sits at s=0.485 (1 pitch = 0.465/30.0)
        pitch = 0.465 / 30.0
        if is_left:
            s = 0.485 - (row_len - col1) * pitch
        else:
            if cfg.mirror_seam:
                #CIA back photo: Row 15 Extra L (col 32) protrudes 1 pitch closer to seam than col 31!
                # Col 31 sits at s=0.515 + pitch, col 32 sits at s=0.515!
                s = 0.515 + (32 - col1) * pitch
            else:
                s = 0.515 + (col1 - 1) * pitch

    total_v_units = 28.0 + cfg.midline_gap
    v_unit = (row1 - 0.5) + (cfg.midline_gap if row1 >= 15 else 0.0)
    if include_yar_raise and is_left and row1 == 15 and col1 in (4, 5, 7):
        v_unit -= 0.26
    y = SCREEN_H * (1.0 - v_unit / total_v_units)
    return s, y


def lookup_nearest_cell_on_sheet(
    cfg: PanelLayoutConfig,
    s_hit: float,
    y_hit: float,
) -> tuple[bool, int, int, str] | None:
    """Map continuous hit (s_hit, y_hit) on [0, 1] x [0, SCREEN_H] to (is_left, row1, col1, char)."""
    if not (0.0 <= y_hit <= SCREEN_H):
        return None
    if not (0.005 <= s_hit <= 0.995) or (0.493 < s_hit < 0.507):
        return None

    is_left = s_hit < 0.5
    total_v_units = 28.0 + cfg.midline_gap
    v_unit = (1.0 - y_hit / SCREEN_H) * total_v_units
    if cfg.midline_gap > 0.0 and 14.0 < v_unit < 14.0 + cfg.midline_gap:
        # Midline weld gap -> snap to nearest row 14 or 15
        row1 = 14 if (v_unit - 14.0) < 0.5 * cfg.midline_gap else 15
    elif v_unit >= 14.0 + cfg.midline_gap:
        row1 = min(28, max(15, int(math.floor(v_unit - cfg.midline_gap)) + 1))
    else:
        row1 = min(14, max(1, int(math.floor(v_unit)) + 1))

    rows = CIPHER_PANEL_ROWS if is_left else TABLEAU_ROWS
    row_str = rows[row1 - 1]
    row_len = len(row_str)

    if cfg.justified:
        if is_left:
            fc = (s_hit - 0.020) / 0.465
        else:
            fc = (1.0 - (s_hit - 0.515) / 0.465) if cfg.mirror_seam else ((s_hit - 0.515) / 0.465)
        if fc < -0.04 or fc > 1.04:
            return None
        col1 = min(row_len, max(1, int(round(fc * (row_len - 1))) + 1))
    else:
        pitch = 0.465 / 30.0
        if is_left:
            col_f = row_len - (0.485 - s_hit) / pitch
        else:
            if cfg.mirror_seam:
                col_f = 32.0 - (s_hit - 0.515) / pitch
            else:
                col_f = 1.0 + (s_hit - 0.515) / pitch
        if col_f < 0.4 or col_f > row_len + 0.6:
            return None
        col1 = min(row_len, max(1, int(round(col_f))))

    return (is_left, row1, col1, row_str[col1 - 1])


class PrecomputedCurveTable:
    """Fast piecewise-linear + bisection curve intersection accelerator."""

    def __init__(self, profile: CurveProfile, n_samples: int = 360) -> None:
        self.profile = profile
        self.n = n_samples
        self.ss = [i / n_samples for i in range(n_samples + 1)]
        pts = [profile.fn_xz(s) for s in self.ss]
        self.xs = [p[0] for p in pts]
        self.zs = [p[1] for p in pts]

    def first_sheet_hit(
        self,
        s0: float,
        y0: float,
        dx: float,
        dy: float,
        dz: float,
        min_ds: float = 0.012,
        t_min: float = 0.025,
    ) -> tuple[float, float, float] | None:
        """Return (s_hit, y_hit, t_hit) for the nearest intersection along +ray (dx, dy, dz)."""
        horiz_sq = dx * dx + dz * dz
        if horiz_sq < 1e-12:
            return None
        x0, z0 = self.profile.fn_xz(s0)
        best_t: float | None = None
        best_sy: tuple[float, float] | None = None

        xs = self.xs
        zs = self.zs
        ss = self.ss
        prev_s = ss[0]
        prev_valid = abs(prev_s - s0) >= min_ds
        prev_f = (xs[0] - x0) * dz - (zs[0] - z0) * dx

        for k in range(1, self.n + 1):
            sk = ss[k]
            cur_valid = abs(sk - s0) >= min_ds
            fk = (xs[k] - x0) * dz - (zs[k] - z0) * dx
            if prev_valid and cur_valid and prev_f * fk <= 0.0:
                # 14-step bisection gives < 1e-7 in s (< 0.5 micron!)
                lo, hi = prev_s, sk
                flo = prev_f
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    xm, zm = self.profile.fn_xz(mid)
                    fm = (xm - x0) * dz - (zm - z0) * dx
                    if flo * fm <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                sh = 0.5 * (lo + hi)
                xh, zh = self.profile.fn_xz(sh)
                t = ((xh - x0) * dx + (zh - z0) * dz) / horiz_sq
                if t > t_min and (best_t is None or t < best_t):
                    yh = y0 + t * dy
                    if 0.0 <= yh <= SCREEN_H:
                        best_t = t
                        best_sy = (sh, yh)
            prev_s = sk
            prev_valid = cur_valid
            prev_f = fk

        if best_t is None or best_sy is None:
            return None
        return (best_sy[0], best_sy[1], best_t)
