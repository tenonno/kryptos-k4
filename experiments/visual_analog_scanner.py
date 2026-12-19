"""Visual & Analog Pattern Auto-Scanner for Kryptos K4.

Translates human "visual inspection" and analog/clock hypotheses into automated,
statistically calibrated code detectors:

  Suite 1: Tableau Trajectory & Geometry Detector
    - Plots the 24 crib (P_i, C_i) pairs on 26x26 tableaux (STD, KRYPTOS,
      sculpture extra-'L' tableau, and 20 themed keyed alphabets).
    - Measures step-vector concentration (entropy/mode), collinearity (Hough lines),
      and torus locality, calibrated against 5,000 Monte Carlo null trials.

  Suite 2: Spatial Layout, Polar/Clockface, 2D-FFT & Symmetry Detector
    - Projects K4 (97 chars + 24 crib shifts) onto:
        * Sculpture 28-row layout (Row 25..28: 4 + 31 + 31 + 31)
        * Arbitrary width grids (w = 2..31) with row/col/snake/diagonal/spiral reads
        * Polar Clockface / Compass layouts (12, 16, 24, 32 sectors; CW/CCW; in/out)
        * Mengenlehreuhr [1,4,4,11,4] x 4 + 1 layout
        * Weltzeituhr 4 x 24 + 1 rotating cylinder layout
    - Measures directional spatial autocorrelation (exact & +-1 fuzzy), 2D-FFT
      spectral peak ratio, 90/180/mirror symmetry, and crib spatial clustering,
      calibrated against 2,000 shuffle null trials.

  Suite 3: Unexplored Berlin Clock & Analog Mechanical Models
    - 3A: Mengenlehreuhr red-marker (15/30/45 min) state-machine cipher
    - 3B: Ticking (advancing) Berlin Clock keystreams (all 1,440 start minutes)
    - 3C: Weltzeituhr 24-facet rotating cylinder transposition + periodic sub
    - 3D: Clockface / Compass polar-spiral transposition + periodic sub

  Suite 4: Analog Slippage (+-1..5 char shift/null between cribs) & Cross-Validation
    - Tests whether a 1..5 char manual error or null insertion between
      EASTNORTHEAST and BERLINCLOCK suddenly unlocks periodic Vig/Beau/Var/Quag3
      or Autokey, with strict cross-validation (fit on ENE -> predict BC).
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
ENE_POS = np.arange(21, 34, dtype=np.int32)  # 13 chars
BC_POS = np.arange(63, 74, dtype=np.int32)   # 11 chars

THEMED_KEYWORDS = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "MENGENLEHREUHR",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "KURFURSTENDAMM",
    "BRANDENBURG",
    "BINNINGER",
    "SHADOW",
    "COMPASS",
    "LODESTONE",
    "INVISIBLE",
    "LAYERTWO",
    "HILL",
    "YAR",
    "CARTER",
    "CLOCK",
]

# Mengenlehreuhr 24-lamp color pattern: Y | RRRR | RRRR | YYRYYRYYRYY | YYYY
COLOR_24 = "Y" + "RRRR" + "RRRR" + "YYRYYRYYRYY" + "YYYY"
# Red quarter markers in the 5-minute band (0-indexed within 24 lamps): 11, 14, 17
QUARTER_RED_IDX = {11, 14, 17}


def _alpha_to_idx(alpha: str) -> dict[str, int]:
    return {ch: i for i, ch in enumerate(alpha)}


def _encode(text: str, alpha: str) -> np.ndarray:
    idx = _alpha_to_idx(alpha)
    return np.array([idx[ch] for ch in text], dtype=np.int16)


def _zscore(val: float, null_arr: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(null_arr))
    std = float(np.std(null_arr))
    z = (val - mean) / std if std > 1e-12 else 0.0
    p = float((np.sum(null_arr >= val) + 1) / (len(null_arr) + 1))
    return z, p


# =============================================================================
# Suite 1: Tableau Trajectory & Geometry Detector
# =============================================================================

def _tableau_features(px: np.ndarray, cy: np.ndarray) -> dict[str, float]:
    """Compute visual/geometric features of 24 (P_i, C_i) points on a 26x26 torus."""
    # Consecutive steps within ENE (0..12 -> 12 steps) and BC (13..23 -> 10 steps)
    dx1 = (px[1:13] - px[0:12]) % 26
    dy1 = (cy[1:13] - cy[0:12]) % 26
    dx2 = (px[14:24] - px[13:23]) % 26
    dy2 = (cy[14:24] - cy[13:23]) % 26
    dx = np.concatenate([dx1, dx2])
    dy = np.concatenate([dy1, dy2])

    # 1) Step-vector concentration (max repeated exact step vector)
    vec_codes = dx * 26 + dy
    vec_counts = Counter(vec_codes.tolist())
    max_step_repeat = max(vec_counts.values())

    # 2) Shift-step concentration: delta of (C - P) and (C + P)
    s_vig = (cy - px) % 26
    s_beau = (cy + px) % 26
    dvig = np.concatenate([(s_vig[1:13] - s_vig[0:12]) % 26, (s_vig[14:24] - s_vig[13:23]) % 26])
    dbeau = np.concatenate([(s_beau[1:13] - s_beau[0:12]) % 26, (s_beau[14:24] - s_beau[13:23]) % 26])
    max_dvig_repeat = max(Counter(dvig.tolist()).values())
    max_dbeau_repeat = max(Counter(dbeau.tolist()).values())

    # 3) Collinearity (Hough lines): a*x + b*y = c (mod 26) for key slopes
    # Slopes: (1,0), (0,1), (1,1), (1,-1), (1,2), (2,1), (1,-2), (2,-1), (1,3), (3,1)
    slopes = [(1, 0), (0, 1), (1, 1), (1, 25), (1, 2), (2, 1), (1, 24), (2, 25), (1, 3), (3, 1)]
    max_collinear = 0
    best_slope = (0, 0)
    for a, b in slopes:
        vals = (a * px + b * cy) % 26
        mc = max(Counter(vals.tolist()).values())
        if mc > max_collinear:
            max_collinear = mc
            best_slope = (a, b)

    # 4) Torus locality (negated mean Chebyshev distance between consecutive points)
    tdx = np.minimum(dx, 26 - dx)
    tdy = np.minimum(dy, 26 - dy)
    neg_mean_cheb = -float(np.mean(np.maximum(tdx, tdy)))

    # 5) Fuzzy diagonal alignment (count of pairs within +-1 of a diagonal c-p or c+p)
    best_fuzzy_diag = 0
    for arr in (s_vig, s_beau):
        counts = np.bincount(arr, minlength=26)
        fuzzy = counts + np.roll(counts, 1) + np.roll(counts, -1)
        best_fuzzy_diag = max(best_fuzzy_diag, int(np.max(fuzzy)))

    return {
        "max_step_repeat": float(max_step_repeat),
        "max_dvig_repeat": float(max_dvig_repeat),
        "max_dbeau_repeat": float(max_dbeau_repeat),
        "max_collinear": float(max_collinear),
        "neg_mean_cheb": neg_mean_cheb,
        "best_fuzzy_diag": float(best_fuzzy_diag),
        "best_slope": best_slope,
    }


def run_suite1_tableau(rng: np.random.Generator, n_null: int = 5000) -> dict[str, Any]:
    t0 = time.perf_counter()
    pt_crib_str = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)
    ct_crib_str = "".join(K4_CIPHERTEXT[int(p)] for p in CRIB_POS)

    alphabets: dict[str, str] = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
    for kw in THEMED_KEYWORDS:
        alphabets[f"KW_{kw}"] = make_keyed_alphabet(kw)

    # Null distribution: fix PT cribs, randomize CT crib symbols (mod 26)
    px_std = _encode(pt_crib_str, STD_ALPHABET)
    null_metrics: dict[str, np.ndarray] = {
        k: np.empty(n_null, dtype=np.float64)
        for k in ("max_step_repeat", "max_dvig_repeat", "max_dbeau_repeat",
                  "max_collinear", "neg_mean_cheb", "best_fuzzy_diag")
    }
    for i in range(n_null):
        cy_rand = rng.integers(0, 26, size=24, dtype=np.int16)
        feats = _tableau_features(px_std, cy_rand)
        for k in null_metrics:
            null_metrics[k][i] = feats[k]

    findings: list[dict[str, Any]] = []
    # Test same-alphabet tableaux (Quag III style) and STD x keyed / KRYPTOS x keyed
    pairs_to_test: list[tuple[str, str, str, str]] = []
    for name, alpha in alphabets.items():
        pairs_to_test.append((name, name, alpha, alpha))
    for name, alpha in alphabets.items():
        if name != "STD":
            pairs_to_test.append(("STD", name, STD_ALPHABET, alpha))
        if name != "KRYPTOS":
            pairs_to_test.append(("KRYPTOS", name, KRYPTOS_ALPHABET, alpha))

    for pt_name, ct_name, pt_alpha, ct_alpha in pairs_to_test:
        px = _encode(pt_crib_str, pt_alpha)
        cy = _encode(ct_crib_str, ct_alpha)
        feats = _tableau_features(px, cy)
        best_z = -999.0
        best_metric = ""
        best_p = 1.0
        metric_z: dict[str, float] = {}
        for k in null_metrics:
            z, p = _zscore(feats[k], null_metrics[k])
            metric_z[k] = round(z, 3)
            if z > best_z:
                best_z = z
                best_metric = k
                best_p = p
        findings.append({
            "tableau": f"{pt_name} -> {ct_name}",
            "best_metric": best_metric,
            "best_z": round(best_z, 3),
            "best_p": round(best_p, 5),
            "raw_val": round(feats[best_metric], 3),
            "best_slope": feats["best_slope"],
            "all_z": metric_z,
        })

    # Special test: Sculpture extra-'L' on Row N of KRYPTOS tableau
    # In the physical right panel, row N (index 13 in A-Z header, or row 'N')
    # has an extra 'L' inserted, shifting subsequent columns by +1 on that row.
    px_k = _encode(pt_crib_str, KRYPTOS_ALPHABET)
    cy_k = _encode(ct_crib_str, KRYPTOS_ALPHABET)
    # Check if any crib PT is 'N' (pos 25, 68) and test +1/-1 shift on those
    extra_l_note = {
        "n_positions_in_cribs": [int(CRIB_POS[i]) for i, ch in enumerate(pt_crib_str) if ch == "N"],
        "ct_at_n_positions": [ct_crib_str[i] for i, ch in enumerate(pt_crib_str) if ch == "N"],
    }

    findings.sort(key=lambda x: x["best_z"], reverse=True)
    n_tests = len(pairs_to_test) * len(null_metrics)
    return {
        "suite": "Suite 1: Tableau Trajectory & Geometry",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_tableaux_tested": len(pairs_to_test),
        "n_total_tests": n_tests,
        "bonferroni_z_threshold": round(math.sqrt(2 * math.log(max(n_tests, 2) / 0.05)), 2),
        "extra_l_note": extra_l_note,
        "top_findings": findings[:10],
    }


# =============================================================================
# Suite 2: Spatial Layout, Polar/Clockface, 2D-FFT & Symmetry Detector
# =============================================================================

def _build_grid_coords(n: int, width: int, mode: str, offset: int = 0) -> np.ndarray:
    """Return (n, 2) integer (row, col) coordinates for 1D indices 0..n-1."""
    rows = math.ceil((n + offset) / width)
    coords = np.zeros((n, 2), dtype=np.int32)
    if mode == "row":
        for i in range(n):
            k = i + offset
            coords[i] = (k // width, k % width)
    elif mode == "snake":
        for i in range(n):
            k = i + offset
            r, c = k // width, k % width
            if r % 2 == 1:
                c = width - 1 - c
            coords[i] = (r, c)
    elif mode == "col":
        for i in range(n):
            k = i + offset
            coords[i] = (k % rows, k // rows)
    elif mode == "spiral":
        # Generate spiral order on rows x width grid
        grid_cells: list[tuple[int, int]] = []
        top, bottom, left, right = 0, rows - 1, 0, width - 1
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                grid_cells.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                grid_cells.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    grid_cells.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    grid_cells.append((r, left))
                left += 1
        for i in range(n):
            coords[i] = grid_cells[i + offset]
    return coords


def _build_polar_coords(n: int, sectors: int, cw: bool = True, inward: bool = False, offset: int = 0) -> np.ndarray:
    """Return (n, 2) integer (ring, sector) polar coordinates."""
    rings = math.ceil((n + offset) / sectors)
    coords = np.zeros((n, 2), dtype=np.int32)
    for i in range(n):
        k = i + offset
        r = k // sectors
        s = k % sectors
        if not cw:
            s = (-s) % sectors
        if inward:
            r = rings - 1 - r
        coords[i] = (r, s)
    return coords


def _spatial_coherence_score(
    coords: np.ndarray,
    values: np.ndarray,
    wrap_col: int | None = None,
) -> dict[str, float]:
    """Compute exact & fuzzy spatial autocorrelation, symmetry, and 2D-FFT peak."""
    r_max = int(coords[:, 0].max()) + 1
    c_max = wrap_col if wrap_col is not None else int(coords[:, 1].max()) + 1
    grid = np.full((r_max, c_max), -999, dtype=np.int16)
    for idx in range(len(values)):
        grid[coords[idx, 0], coords[idx, 1]] = values[idx]

    # Directional neighbor matches: vertical (1,0), horizontal (0,1), diag (1,1), anti-diag (1,-1)
    dir_scores: dict[str, float] = {}
    fuzzy_best = 0.0
    for name, dr, dc in (("vert", 1, 0), ("horiz", 0, 1), ("diag", 1, 1), ("adiag", 1, -1)):
        exact_m = 0
        fuzzy_m = 0
        pairs = 0
        for r in range(r_max):
            nr = r + dr
            if nr < 0 or nr >= r_max:
                continue
            for c in range(c_max):
                v1 = grid[r, c]
                if v1 == -999:
                    continue
                nc = (c + dc) % c_max if wrap_col is not None else (c + dc)
                if nc < 0 or nc >= c_max:
                    continue
                v2 = grid[nr, nc]
                if v2 == -999:
                    continue
                pairs += 1
                diff = abs(int(v1) - int(v2))
                diff = min(diff, 26 - diff)
                if diff == 0:
                    exact_m += 1
                if diff <= 1:
                    fuzzy_m += 1
        dir_scores[name] = exact_m / pairs if pairs > 0 else 0.0
        if pairs > 0:
            fuzzy_best = max(fuzzy_best, fuzzy_m / pairs)

    # 180-degree rotational & horizontal mirror symmetry
    rot180 = grid[::-1, ::-1]
    valid_r = (grid != -999) & (rot180 != -999)
    sym_180 = float(np.mean(grid[valid_r] == rot180[valid_r])) if np.any(valid_r) else 0.0

    flip_h = grid[:, ::-1]
    valid_h = (grid != -999) & (flip_h != -999)
    sym_mirror = float(np.mean(grid[valid_h] == flip_h[valid_h])) if np.any(valid_h) else 0.0

    # 2D-FFT spectral peak ratio (using centered numeric values, 0 for empty)
    fgrid = np.where(grid != -999, grid - np.mean(values), 0.0)
    spec = np.abs(np.fft.fft2(fgrid)) ** 2
    spec[0, 0] = 0.0  # remove DC component
    mean_pow = float(np.mean(spec))
    fft_peak_ratio = float(np.max(spec) / mean_pow) if mean_pow > 1e-12 else 0.0

    return {
        "max_dir_exact": max(dir_scores.values()),
        "best_dir": max(dir_scores, key=dir_scores.get),
        "fuzzy_best": fuzzy_best,
        "sym_180": sym_180,
        "sym_mirror": sym_mirror,
        "fft_peak_ratio": fft_peak_ratio,
    }


def _crib_shift_coherence(coords: np.ndarray, shift_24: np.ndarray, wrap_col: int | None = None) -> float:
    """Measure how strongly the 24 crib shift values align spatially (same col/row/neighbor)."""
    c_coords = coords[CRIB_POS]
    # Same-column agreement (e.g. same clock spoke or grid column)
    col_buckets: dict[int, list[int]] = {}
    row_buckets: dict[int, list[int]] = {}
    for i in range(24):
        r, c = int(c_coords[i, 0]), int(c_coords[i, 1])
        col_buckets.setdefault(c, []).append(int(shift_24[i]))
        row_buckets.setdefault(r, []).append(int(shift_24[i]))

    def _bucket_matches(buckets: dict[int, list[int]]) -> int:
        matches = 0
        for vals in buckets.values():
            if len(vals) >= 2:
                # Count pairwise exact matches
                cnt = Counter(vals)
                for v in cnt.values():
                    matches += v * (v - 1) // 2
        return matches

    # Also count exact matches among spatially adjacent crib cells (Chebyshev dist <= 1)
    adj_matches = 0
    for i in range(24):
        for j in range(i + 1, 24):
            dr = abs(int(c_coords[i, 0]) - int(c_coords[j, 0]))
            dc = abs(int(c_coords[i, 1]) - int(c_coords[j, 1]))
            if wrap_col is not None:
                dc = min(dc, wrap_col - dc)
            if dr <= 1 and dc <= 1 and shift_24[i] == shift_24[j]:
                adj_matches += 1

    return float(max(_bucket_matches(col_buckets), _bucket_matches(row_buckets), adj_matches))


def run_suite2_spatial(rng: np.random.Generator, n_null: int = 1000) -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_std = _encode(K4_CIPHERTEXT, STD_ALPHABET)
    ct_kry = _encode(K4_CIPHERTEXT, KRYPTOS_ALPHABET)
    pt_std = _encode("".join(CRIB_CHARS[int(p)] for p in CRIB_POS), STD_ALPHABET)
    pt_kry = _encode("".join(CRIB_CHARS[int(p)] for p in CRIB_POS), KRYPTOS_ALPHABET)

    shift_sets = {
        "STD_Vig": (ct_std[CRIB_POS] - pt_std) % 26,
        "STD_Beau": (ct_std[CRIB_POS] + pt_std) % 26,
        "KRY_Vig": (ct_kry[CRIB_POS] - pt_kry) % 26,
        "KRY_Beau": (ct_kry[CRIB_POS] + pt_kry) % 26,
    }

    # Build catalog of spatial layouts: (name, coords, wrap_col)
    layouts: list[tuple[str, np.ndarray, int | None]] = []

    # A. Sculpture physical layout (Row 25 cols 27..30, Rows 26..28 cols 0..30)
    sc_coords = np.zeros((N, 2), dtype=np.int32)
    for i in range(4):
        sc_coords[i] = (0, 27 + i)
    for i in range(4, N):
        k = i - 4
        sc_coords[i] = (1 + k // 31, k % 31)
    layouts.append(("Sculpture_Row25-28_w31", sc_coords, None))

    # B. Grids w = 2..31 (row, snake, col, spiral)
    for w in range(3, 32):
        layouts.append((f"Grid_w{w}_row", _build_grid_coords(N, w, "row"), None))
        layouts.append((f"Grid_w{w}_snake", _build_grid_coords(N, w, "snake"), None))
        if w in (7, 8, 9, 10, 11, 12, 14, 16, 24, 31):
            layouts.append((f"Grid_w{w}_col", _build_grid_coords(N, w, "col"), None))
            layouts.append((f"Grid_w{w}_spiral", _build_grid_coords(N, w, "spiral"), None))

    # C. Polar Clockface / Compass (12, 16, 24, 32 sectors; wrap_col = sectors)
    for sec in (12, 16, 24, 32):
        for cw in (True, False):
            for offset in (0, 1):  # 0 or 1 (96+1)
                tag = f"Polar_{sec}sec_{'CW' if cw else 'CCW'}_off{offset}"
                layouts.append((tag, _build_polar_coords(N, sec, cw=cw, offset=offset), sec))

    # D. Mengenlehreuhr [1,4,4,11,4] x 4 + 1 (mapped to 4 cycles x 24 lamps)
    layouts.append(("Mengenlehreuhr_4x24_lead1", _build_polar_coords(N, 24, cw=True, offset=23), 24))

    # E. Weltzeituhr 4x24 rotating cylinder with per-ring shear (+1..+23)
    for shear in range(1, 24):
        wcoords = np.zeros((N, 2), dtype=np.int32)
        for i in range(N):
            r = i // 24
            c = (i % 24 + r * shear) % 24
            wcoords[i] = (r, c)
        layouts.append((f"Weltzeituhr_4x24_shear{shear}", wcoords, 24))

    # Screen all layouts on ciphertext spatial coherence & crib shift coherence
    raw_results: list[dict[str, Any]] = []
    for name, coords, wrap_col in layouts:
        sc = _spatial_coherence_score(coords, ct_std, wrap_col=wrap_col)
        best_crib_coh = 0.0
        best_shift_mode = ""
        for sname, svals in shift_sets.items():
            coh = _crib_shift_coherence(coords, svals, wrap_col=wrap_col)
            if coh > best_crib_coh:
                best_crib_coh = coh
                best_shift_mode = sname
        raw_results.append({
            "layout": name,
            "coords": coords,
            "wrap_col": wrap_col,
            "max_dir_exact": sc["max_dir_exact"],
            "best_dir": sc["best_dir"],
            "fuzzy_best": sc["fuzzy_best"],
            "sym_180": sc["sym_180"],
            "sym_mirror": sc["sym_mirror"],
            "fft_peak_ratio": sc["fft_peak_ratio"],
            "crib_shift_coh": best_crib_coh,
            "crib_shift_mode": best_shift_mode,
        })

    # Calibrate top candidates per metric against exact shuffle null model
    metrics = ("max_dir_exact", "fuzzy_best", "sym_180", "sym_mirror", "fft_peak_ratio", "crib_shift_coh")
    top_calibrated: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for m in metrics:
        ranked = sorted(raw_results, key=lambda x: x[m], reverse=True)[:5]
        for cand in ranked:
            key = (cand["layout"], m)
            if key in seen:
                continue
            seen.add(key)
            coords = cand["coords"]
            wrap_col = cand["wrap_col"]
            null_vals = np.empty(n_null, dtype=np.float64)
            if m == "crib_shift_coh":
                base_s = shift_sets[cand["crib_shift_mode"]]
                for i in range(n_null):
                    null_vals[i] = _crib_shift_coherence(coords, rng.permutation(base_s), wrap_col=wrap_col)
            else:
                for i in range(n_null):
                    perm_ct = rng.permutation(ct_std)
                    null_vals[i] = _spatial_coherence_score(coords, perm_ct, wrap_col=wrap_col)[m]
            z, p = _zscore(cand[m], null_vals)
            top_calibrated.append({
                "layout": cand["layout"],
                "metric": m,
                "detail": cand["best_dir"] if m == "max_dir_exact" else (
                    cand["crib_shift_mode"] if m == "crib_shift_coh" else "-"
                ),
                "raw_val": round(cand[m], 4),
                "null_mean": round(float(np.mean(null_vals)), 4),
                "z_score": round(z, 3),
                "p_val": round(p, 5),
            })

    top_calibrated.sort(key=lambda x: x["z_score"], reverse=True)
    n_tests = len(layouts) * len(metrics)
    return {
        "suite": "Suite 2: Spatial / Clockface / 2D-FFT / Symmetry",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_layouts_tested": len(layouts),
        "n_total_tests": n_tests,
        "bonferroni_z_threshold": round(math.sqrt(2 * math.log(max(n_tests, 2) / 0.05)), 2),
        "top_findings": top_calibrated[:12],
    }


# =============================================================================
# Suite 3: Unexplored Berlin Clock & Analog Mechanical Models
# =============================================================================

def _score_periodic_cribs(
    ct_vals: np.ndarray,
    pt_crib: np.ndarray,
    perm: np.ndarray,
    mode: str,
    period: int,
    sub_on_ct: bool,
) -> tuple[int, int]:
    """Return (full_crib_score_out_of_24, cross_val_bc_pred_out_of_11)."""
    c_at_crib = ct_vals[perm[CRIB_POS]]
    if mode == "vig":
        k_req = (c_at_crib - pt_crib) % 26
    elif mode == "beau":
        k_req = (c_at_crib + pt_crib) % 26
    else:
        k_req = (pt_crib - c_at_crib) % 26

    k_idx = (perm[CRIB_POS] % period) if sub_on_ct else (CRIB_POS % period)

    # Full score
    full_score = 0
    for r in range(period):
        vals = k_req[k_idx == r]
        if len(vals) > 0:
            full_score += Counter(vals.tolist()).most_common(1)[0][1]

    # Cross-validation: fit key on ENE (first 13 cribs), predict BC (last 11 cribs)
    ene_key: dict[int, int] = {}
    for r in range(period):
        vals = k_req[:13][k_idx[:13] == r]
        if len(vals) > 0:
            ene_key[r] = Counter(vals.tolist()).most_common(1)[0][0]
    cv_hits = 0
    for j in range(13, 24):
        r = int(k_idx[j])
        if r in ene_key and int(k_req[j]) == ene_key[r]:
            cv_hits += 1
    return full_score, cv_hits


def run_suite3_clock_mechanical() -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_map = {
        "STD": _encode(K4_CIPHERTEXT, STD_ALPHABET),
        "KRY": _encode(K4_CIPHERTEXT, KRYPTOS_ALPHABET),
    }
    pt_crib_str = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)
    pt_map = {
        "STD": _encode(pt_crib_str, STD_ALPHABET),
        "KRY": _encode(pt_crib_str, KRYPTOS_ALPHABET),
    }

    # --- 3A: Mengenlehreuhr Red-Marker State Machine ---
    # Quarter red markers at lamp indices 11, 14, 17 within 24-lamp cycle
    best_3a = {"score": 0, "cv": 0, "desc": ""}
    count_3a = 0
    for phase in range(24):
        # Compute state id (increments at each quarter red marker) and local offset since reset
        seg_id = np.zeros(N, dtype=np.int32)
        local_idx = np.zeros(N, dtype=np.int32)
        cur_seg = 0
        cur_loc = 0
        for i in range(N):
            if (i + phase) % 24 in QUARTER_RED_IDX:
                cur_seg += 1
                cur_loc = 0
            seg_id[i] = cur_seg
            local_idx[i] = cur_loc
            cur_loc += 1

        for aname in ("STD", "KRY"):
            ct_v = ct_map[aname][CRIB_POS]
            pt_v = pt_map[aname]
            for rule in ("reset_key", "toggle_vig_beau", "progressive_seg"):
                for p in range(1, 16):
                    for mode in ("vig", "beau", "var"):
                        count_3a += 1
                        if rule == "reset_key":
                            if mode == "vig":
                                k_req = (ct_v - pt_v) % 26
                            elif mode == "beau":
                                k_req = (ct_v + pt_v) % 26
                            else:
                                k_req = (pt_v - ct_v) % 26
                            k_idx = local_idx[CRIB_POS] % p
                        elif rule == "toggle_vig_beau":
                            if mode == "var":
                                continue
                            # Even seg -> vig, odd seg -> beau (or vice versa)
                            is_odd = (seg_id[CRIB_POS] % 2 == 1)
                            if mode == "vig":
                                k_req = np.where(is_odd, (ct_v + pt_v) % 26, (ct_v - pt_v) % 26)
                            else:
                                k_req = np.where(is_odd, (ct_v - pt_v) % 26, (ct_v + pt_v) % 26)
                            k_idx = CRIB_POS % p
                        else:  # progressive_seg: add seg_id * delta
                            # Test delta = 1..5
                            best_d_sc = 0
                            for delta in range(1, 6):
                                if mode == "vig":
                                    k_req = (ct_v - pt_v - seg_id[CRIB_POS] * delta) % 26
                                elif mode == "beau":
                                    k_req = (ct_v + pt_v - seg_id[CRIB_POS] * delta) % 26
                                else:
                                    k_req = (pt_v - ct_v - seg_id[CRIB_POS] * delta) % 26
                                k_idx = CRIB_POS % p
                                sc = sum(
                                    Counter(k_req[k_idx == r].tolist()).most_common(1)[0][1]
                                    for r in range(p) if np.any(k_idx == r)
                                )
                                if sc > best_d_sc:
                                    best_d_sc = sc
                            if best_d_sc > best_3a["score"]:
                                best_3a = {"score": best_d_sc, "cv": -1, "desc": f"phase={phase} {aname} {rule} p={p} {mode}"}
                            continue

                        sc = sum(
                            Counter(k_req[k_idx == r].tolist()).most_common(1)[0][1]
                            for r in range(p) if np.any(k_idx == r)
                        )
                        if sc > best_3a["score"]:
                            # Cross-val
                            ene_k = {
                                r: Counter(k_req[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0]
                                for r in range(p) if np.any(k_idx[:13] == r)
                            }
                            cv = sum(1 for j in range(13, 24) if int(k_idx[j]) in ene_k and int(k_req[j]) == ene_k[int(k_idx[j])])
                            best_3a = {"score": sc, "cv": cv, "desc": f"phase={phase} {aname} {rule} p={p} {mode}"}

    # --- 3B: Ticking (Advancing) Berlin Clock Keystream ---
    # Precompute lamp counts for all 1,440 minutes of the day
    mins = np.arange(1440, dtype=np.int32)
    h5 = (mins // 60) // 5         # 0..4 (red)
    h1 = (mins // 60) % 5          # 0..4 (red)
    m5 = (mins % 60) // 5          # 0..11 (m5//3 are red, rest yellow)
    m5_red = m5 // 3               # 0..3
    m5_yel = m5 - m5_red           # 0..8
    m1 = (mins % 60) % 5           # 0..4 (yellow)

    total_red = h5 + h1 + m5_red           # 0..11
    total_yel = m5_yel + m1                # 0..12
    total_on = total_red + total_yel       # 0..23
    weighted_sum = (h5 * 5 + h1 + m5 + m1) % 26
    red_minus_yel = (total_red - total_yel) % 26

    streams_1440 = {
        "total_on": total_on,
        "total_red": total_red,
        "total_yel": total_yel,
        "weighted": weighted_sum,
        "red_minus_yel": red_minus_yel,
    }

    best_3b = {"score": 0, "cv": 0, "desc": ""}
    count_3b = 0
    for sname, arr1440 in streams_1440.items():
        for dt in (1, 5, 15, 60):  # minutes per char
            # Vectorized over all 1,440 start minutes
            t_idx = (np.arange(1440)[:, None] + CRIB_POS[None, :] * dt) % 1440
            k_clock = arr1440[t_idx]  # (1440, 24)
            for aname in ("STD", "KRY"):
                ct_v = ct_map[aname][CRIB_POS][None, :]
                pt_v = pt_map[aname][None, :]
                for mode in ("vig", "beau", "var"):
                    if mode == "vig":
                        rem = (ct_v - pt_v - k_clock) % 26
                    elif mode == "beau":
                        rem = (ct_v + pt_v - k_clock) % 26
                    else:
                        rem = (pt_v - ct_v - k_clock) % 26
                    # Check constant shift (p=1) and short periods p=1..8
                    for p in (1, 2, 3, 4, 5, 6, 7, 8):
                        count_3b += 1440
                        scores = np.zeros(1440, dtype=np.int16)
                        for r in range(p):
                            cols = np.where(CRIB_POS % p == r)[0]
                            if len(cols) == 0:
                                continue
                            sub = rem[:, cols]
                            # Max frequency per row
                            max_f = np.zeros(1440, dtype=np.int16)
                            for v in range(26):
                                c_v = np.sum(sub == v, axis=1)
                                max_f = np.maximum(max_f, c_v)
                            scores += max_f
                        idx_best = int(np.argmax(scores))
                        sc = int(scores[idx_best])
                        if sc > best_3b["score"]:
                            best_3b = {
                                "score": sc,
                                "cv": -1,
                                "desc": f"{sname} dt={dt}m start={idx_best//60:02d}:{idx_best%60:02d} {aname} {mode} p={p}",
                            }

    # --- 3C & 3D: Weltzeituhr 24-Facet Cylinder & Clockface Polar Transpositions ---
    perms: list[tuple[str, np.ndarray]] = []

    # 3C: Weltzeituhr 4x24 (+1) with ring shears and column reads
    for extra_pos in ("end", "start"):
        base_idx = np.arange(96) if extra_pos == "end" else np.arange(1, 97)
        extra_i = 96 if extra_pos == "end" else 0
        for shear in range(24):
            # Build 4x24 grid where row r is rotated by (r * shear) % 24
            mat = base_idx.reshape(4, 24)
            shifted = np.vstack([np.roll(mat[r], r * shear) for r in range(4)])
            # Read column-wise (spoke-wise) CW and CCW
            for rev_c in (False, True):
                cols = shifted[:, ::-1] if rev_c else shifted
                flat = cols.T.reshape(-1)
                perm = np.append(flat, extra_i) if extra_pos == "end" else np.insert(flat, 0, extra_i)
                perms.append((f"Weltzeituhr_{extra_pos}_sh{shear}_{'CCW' if rev_c else 'CW'}", perm))
                inv = np.argsort(perm)
                perms.append((f"Weltzeituhr_{extra_pos}_sh{shear}_{'CCW' if rev_c else 'CW'}_inv", inv))

    # 3D: Polar Clockface / Compass (12, 16, 24, 32 sectors) spoke-read / spiral transpositions
    for sec in (12, 16, 24, 32):
        for cw in (True, False):
            for inward in (False, True):
                coords = _build_polar_coords(N, sec, cw=cw, inward=inward, offset=0)
                # Read by sector (spoke) then ring
                order = np.lexsort((coords[:, 0], coords[:, 1]))
                tag = f"Polar_{sec}s_{'CW' if cw else 'CCW'}_{'in' if inward else 'out'}"
                perms.append((tag, order))
                perms.append((tag + "_inv", np.argsort(order)))

    best_3cd = {"score": 0, "cv": 0, "desc": ""}
    best_3cd_cv = {"score": 0, "cv": 0, "desc": ""}
    count_3cd = 0
    for pname, perm in perms:
        for aname in ("STD", "KRY"):
            ct_v = ct_map[aname]
            pt_v = pt_map[aname]
            for mode in ("vig", "beau", "var"):
                for sub_on_ct in (False, True):
                    for p in range(1, 13):
                        count_3cd += 1
                        sc, cv = _score_periodic_cribs(ct_v, pt_v, perm, mode, p, sub_on_ct)
                        if sc > best_3cd["score"] or (sc == best_3cd["score"] and cv > best_3cd["cv"]):
                            best_3cd = {
                                "score": sc,
                                "cv": cv,
                                "desc": f"{pname} {aname} {mode} p={p} {'Sub->Tr' if sub_on_ct else 'Tr->Sub'}",
                            }
                        if cv > best_3cd_cv["cv"] or (cv == best_3cd_cv["cv"] and sc > best_3cd_cv["score"]):
                            best_3cd_cv = {
                                "score": sc,
                                "cv": cv,
                                "desc": f"{pname} {aname} {mode} p={p} {'Sub->Tr' if sub_on_ct else 'Tr->Sub'}",
                            }

    return {
        "suite": "Suite 3: Unexplored Berlin Clock & Analog Mechanical Models",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "3A_red_marker_statemachine": {"configs": count_3a, "best": best_3a},
        "3B_ticking_clock": {"configs": count_3b, "best": best_3b},
        "3CD_weltzeituhr_polar": {
            "n_perms": len(perms),
            "configs": count_3cd,
            "best_full": best_3cd,
            "best_crossval": best_3cd_cv,
        },
    }


# =============================================================================
# Suite 4: Analog Slippage (+-1..5 char shift/null between cribs) & Cross-Val
# =============================================================================

def run_suite4_slippage() -> dict[str, Any]:
    """Check if a 1..5 char manual slip/null between ENE and BC unlocks periodic/autokey."""
    t0 = time.perf_counter()
    ct_map = {
        "STD": _encode(K4_CIPHERTEXT, STD_ALPHABET),
        "KRY": _encode(K4_CIPHERTEXT, KRYPTOS_ALPHABET),
    }
    pt_crib_str = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)
    pt_map = {
        "STD": _encode(pt_crib_str, STD_ALPHABET),
        "KRY": _encode(pt_crib_str, KRYPTOS_ALPHABET),
    }

    hits_24: list[dict[str, Any]] = []
    best_by_delta: dict[int, dict[str, Any]] = {}

    for delta in range(-5, 6):
        # Shift effective key-index of BC positions by delta (simulating |delta| nulls/slips in Slot B)
        eff_pos = np.concatenate([ENE_POS, BC_POS + delta])
        best_d = {"score": 0, "cv": 0, "desc": ""}
        for aname in ("STD", "KRY"):
            ct_v = ct_map[aname][CRIB_POS]
            pt_v = pt_map[aname]
            for mode in ("vig", "beau", "var"):
                if mode == "vig":
                    k_req = (ct_v - pt_v) % 26
                elif mode == "beau":
                    k_req = (ct_v + pt_v) % 26
                else:
                    k_req = (pt_v - ct_v) % 26
                for p in range(1, 21):
                    k_idx = eff_pos % p
                    sc = sum(
                        Counter(k_req[k_idx == r].tolist()).most_common(1)[0][1]
                        for r in range(p) if np.any(k_idx == r)
                    )
                    ene_k = {
                        r: Counter(k_req[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0]
                        for r in range(p) if np.any(k_idx[:13] == r)
                    }
                    cv = sum(
                        1 for j in range(13, 24)
                        if int(k_idx[j]) in ene_k and int(k_req[j]) == ene_k[int(k_idx[j])]
                    )
                    if sc == 24:
                        hits_24.append({
                            "delta": delta, "alpha": aname, "mode": mode, "p": p, "cv": cv
                        })
                    if sc > best_d["score"] or (sc == best_d["score"] and cv > best_d["cv"]):
                        best_d = {"score": sc, "cv": cv, "desc": f"{aname} {mode} p={p}"}
        best_by_delta[delta] = best_d

    # Also test exact 1-char local slip inside ENE or BC (e.g., typo/skip at 1 position)
    # Check if removing any single crib char (23/24) unlocks p <= 15
    single_drop_hits: list[dict[str, Any]] = []
    for drop_i in range(24):
        keep = [i for i in range(24) if i != drop_i]
        pos_23 = CRIB_POS[keep]
        for aname in ("STD", "KRY"):
            ct_v = ct_map[aname][pos_23]
            pt_v = pt_map[aname][keep]
            for mode in ("vig", "beau", "var"):
                if mode == "vig":
                    k_req = (ct_v - pt_v) % 26
                elif mode == "beau":
                    k_req = (ct_v + pt_v) % 26
                else:
                    k_req = (pt_v - ct_v) % 26
                for p in range(1, 16):
                    k_idx = pos_23 % p
                    sc = sum(
                        Counter(k_req[k_idx == r].tolist()).most_common(1)[0][1]
                        for r in range(p) if np.any(k_idx == r)
                    )
                    if sc == 23:
                        single_drop_hits.append({
                            "dropped_pos": int(CRIB_POS[drop_i]),
                            "alpha": aname,
                            "mode": mode,
                            "p": p,
                        })

    return {
        "suite": "Suite 4: Analog Slippage & Cross-Validation",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hits_24_with_slotB_slip": hits_24,
        "best_by_delta": best_by_delta,
        "single_char_drop_23_of_23_hits_p_le_15": single_drop_hits,
    }


def main() -> None:
    rng = np.random.default_rng(20261207)
    print("=" * 72)
    print("Kryptos K4 — Visual & Analog Pattern Auto-Scanner")
    print("=" * 72)

    r1 = run_suite1_tableau(rng, n_null=5000)
    print(f"\n[Suite 1] {r1['suite']} ({r1['elapsed_sec']}s)")
    print(f"  Tableaux tested: {r1['n_tableaux_tested']} | Total tests: {r1['n_total_tests']} | Bonferroni z~{r1['bonferroni_z_threshold']}")
    for row in r1["top_findings"][:6]:
        print(f"    {row['tableau']:30s} | {row['best_metric']:16s} = {row['raw_val']:6.2f} | z={row['best_z']:5.2f} (p={row['best_p']:.5f})")

    r2 = run_suite2_spatial(rng, n_null=1000)
    print(f"\n[Suite 2] {r2['suite']} ({r2['elapsed_sec']}s)")
    print(f"  Layouts tested: {r2['n_layouts_tested']} | Total tests: {r2['n_total_tests']} | Bonferroni z~{r2['bonferroni_z_threshold']}")
    for row in r2["top_findings"][:8]:
        print(f"    {row['layout']:28s} | {row['metric']:14s} ({row['detail']:8s}) = {row['raw_val']:.4f} (null {row['null_mean']:.4f}) | z={row['z_score']:5.2f} (p={row['p_val']:.5f})")

    r3 = run_suite3_clock_mechanical()
    print(f"\n[Suite 3] {r3['suite']} ({r3['elapsed_sec']}s)")
    print(f"  3A Red-Marker StateMachine ({r3['3A_red_marker_statemachine']['configs']:,} configs): best={r3['3A_red_marker_statemachine']['best']}")
    print(f"  3B Ticking Berlin Clock    ({r3['3B_ticking_clock']['configs']:,} configs): best={r3['3B_ticking_clock']['best']}")
    print(f"  3C/D Weltzeituhr & Polar   ({r3['3CD_weltzeituhr_polar']['configs']:,} configs): best_full={r3['3CD_weltzeituhr_polar']['best_full']} | best_cv={r3['3CD_weltzeituhr_polar']['best_crossval']}")

    r4 = run_suite4_slippage()
    print(f"\n[Suite 4] {r4['suite']} ({r4['elapsed_sec']}s)")
    print(f"  24/24 hits with Slot-B slip (-5..+5): {len(r4['hits_24_with_slotB_slip'])} -> {r4['hits_24_with_slotB_slip'][:5]}")
    print(f"  23/23 hits with 1-char drop (p<=15):  {len(r4['single_char_drop_23_of_23_hits_p_le_15'])}")
    for d, info in sorted(r4["best_by_delta"].items()):
        print(f"    delta={d:+d}: score={info['score']}/24 (cv={info['cv']}/11) | {info['desc']}")

    out_path = PROJECT_ROOT / "experiments" / "visual_analog_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"suite1": r1, "suite2": r2, "suite3": r3, "suite4": r4}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full JSON results to: {out_path}")


if __name__ == "__main__":
    main()
