"""Preregistered comparison of printed K4 row boundaries across Kryptos and Antipodes.

Compares the three objectively recovered physical K4 row layouts:
  1. Kryptos (CIA, 1990):          4 + 31 + 31 + 31 = 97  (breaks at 4, 35, 66)
  2. Antipodes Copy 1 (1997):      3 + 34 + 35 + 25 = 97  (breaks at 3, 37, 72)
  3. Antipodes Copy 2 (1997):     14 + 34 + 34 + 15 = 97  (breaks at 14, 48, 82)

All Antipodes Copy 1 and Copy 2 strings below were read directly from overlapping
published photographs (Elonka Dunin Antipodes Archive, Hirshhorn 1997 version;
see notes/antipodes_comparison.md for exact URLs, EXIF dates, and crop boxes).
No K4 plaintext search is performed.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.sculpture_layout import CIPHER_PANEL_ROWS

OUT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Directly-read physical row layouts (including full row context where read)
# ---------------------------------------------------------------------------

# Kryptos rows 25-28 from k4.sculpture_layout (col_start is 0-based column in row)
KRYPTOS_K4_ROWS: list[tuple[int, str]] = [
    (27, CIPHER_PANEL_ROWS[24][27:]),  # col 27..30 (len 4)
    (0, CIPHER_PANEL_ROWS[25]),        # col 0..30  (len 31)
    (0, CIPHER_PANEL_ROWS[26]),        # col 0..30  (len 31)
    (0, CIPHER_PANEL_ROWS[27]),        # col 0..30  (len 31)
]

# Antipodes Copy 1 (upper English ciphertext block, rows 10-13 of ciphertext)
# Full rows read directly from Antipodes12.jpg (left edge), Antipodes9.jpg (left-mid),
# Antipodes5.jpg (backlit mirrored full-width), AntipodesDetail.jpg (close-up),
# and Antipodes11.jpg (right edge).
ANTIPODES_C1_FULL_ROWS: list[str] = [
    "EUHEECDMRIPFEIMEHNLSSTTRTVDOHW?OBK",     # len 34; K4 starts at col 31 ("OBK", len 3)
    "RUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTW",     # len 34; all K4 (len 34)
    "TQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZF",    # len 35; all K4 (len 35)
    "PKWGDKZXTJCDIGKUHUAUEKCAR EMUFPHZL",     # len 34 (incl. 1 space); K4 is cols 0..24 (len 25)
]
ANTIPODES_C1_K4_ROWS: list[tuple[int, str]] = [
    (31, ANTIPODES_C1_FULL_ROWS[0][31:]),
    (0, ANTIPODES_C1_FULL_ROWS[1]),
    (0, ANTIPODES_C1_FULL_ROWS[2]),
    (0, ANTIPODES_C1_FULL_ROWS[3][:25]),
]

# Antipodes Copy 2 (lower English ciphertext block)
# Full rows read directly from Antipodes8.jpg (left edge), Antipodes1.jpg (backlit mirrored),
# and Antipodes6.jpg (right edge), with right-edge breaks independently confirmed in Kryptos2Large.jpg.
ANTIPODES_C2_FULL_ROWS: list[str] = [
    "FEIMEHNLSSTTRTVDOHW?OBKRUOXOGHULBS",     # len 34; K4 starts at col 20 (len 14)
    "OLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZ",     # len 34; all K4 (len 34)
    "WATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJ",     # len 34; all K4 (len 34)
    "CDIGKUHUAUEKCAREMUFPHZLRFAXYUSDJKZ",     # len 34; K4 is cols 0..14 (len 15), NO space before K1
]
ANTIPODES_C2_K4_ROWS: list[tuple[int, str]] = [
    (20, ANTIPODES_C2_FULL_ROWS[0][20:]),
    (0, ANTIPODES_C2_FULL_ROWS[1]),
    (0, ANTIPODES_C2_FULL_ROWS[2]),
    (0, ANTIPODES_C2_FULL_ROWS[3][:15]),
]

LAYOUTS: dict[str, list[tuple[int, str]]] = {
    "Kryptos_1990": KRYPTOS_K4_ROWS,
    "Antipodes_Copy1_1997": ANTIPODES_C1_K4_ROWS,
    "Antipodes_Copy2_1997": ANTIPODES_C2_K4_ROWS,
}


def layout_coords(rows: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """Return 0-based (row, col) for each K4 index 0..96."""
    coords: list[tuple[int, int]] = []
    for r, (c0, seg) in enumerate(rows):
        for off in range(len(seg)):
            coords.append((r, c0 + off))
    return coords


def row_breaks(rows: list[tuple[int, str]]) -> list[int]:
    """Return 0-based K4 indices where a new physical row begins (excluding 0)."""
    acc = 0
    breaks = []
    for _, seg in rows[:-1]:
        acc += len(seg)
        breaks.append(acc)
    return breaks


def neighbor_edges(coords: list[tuple[int, int]], delta: tuple[int, int]) -> set[tuple[int, int]]:
    """Return directed edges (parent_idx, child_idx) where child = parent - delta."""
    cell_to_idx = {cell: i for i, cell in enumerate(coords)}
    edges: set[tuple[int, int]] = set()
    dr, dc = delta
    for i, (r, c) in enumerate(coords):
        p = cell_to_idx.get((r + dr, c + dc))
        if p is not None:
            edges.add((p, i))
    return edges


def row_phase_fits(
    coords: list[tuple[int, int]],
    alphabet: str,
    mode: str,
    period: int,
) -> tuple[int, bool]:
    """Check if row-dependent phase periodic Vig/Beau fits all 24 cribs (exact row_phase_cribs test)."""
    by_row: dict[int, list[tuple[int, str, str]]] = {}
    for pos, pt in sorted(CRIB_CHARS.items()):
        r, c = coords[pos]
        by_row.setdefault(r, []).append((c, pt, K4_CIPHERTEXT[pos]))

    requirements: list[dict[int, int]] = []
    for r in sorted(by_row):
        slots: dict[int, int] = {}
        for col, pt, ct in by_row[r]:
            cv, pv = alphabet.index(ct), alphabet.index(pt)
            key = (cv + pv if mode == "Beaufort" else cv - pv) % 26
            slot = col % period
            if slots.setdefault(slot, key) != key:
                return 0, False
        requirements.append(slots)

    fits = 0
    zero_fits = False
    for relative in product(range(period), repeat=len(requirements) - 1):
        merged = requirements[0].copy()
        for phase, slots in zip(relative, requirements[1:]):
            shifted = {(slot + phase) % period: key for slot, key in slots.items()}
            if any(slot in merged and merged[slot] != key for slot, key in shifted.items()):
                break
            merged.update(shifted)
        else:
            fits += 1
            if not any(relative):
                zero_fits = True
    return fits, zero_fits


def vertical_coincidence_test(
    coords: list[tuple[int, int]],
    n_shuffles: int = 1000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Compare exact vertical-neighbor (up) coincidence rate on K4 vs fixed-composition shuffles."""
    edges = sorted(neighbor_edges(coords, (-1, 0)))
    obs = sum(1 for p, i in edges if K4_CIPHERTEXT[p] == K4_CIPHERTEXT[i])
    rng = random.Random(seed)
    chars = list(K4_CIPHERTEXT)
    ge = 0
    tot = 0
    for _ in range(n_shuffles):
        rng.shuffle(chars)
        c = sum(1 for p, i in edges if chars[p] == chars[i])
        tot += c
        if c >= obs:
            ge += 1
    return {
        "n_vertical_pairs": len(edges),
        "k4_matches": obs,
        "k4_rate": round(obs / len(edges), 5) if edges else 0.0,
        "ctrl_mean_matches": round(tot / n_shuffles, 4),
        "empirical_p_ge": round((1 + ge) / (n_shuffles + 1), 5),
    }


def main() -> None:
    # 1. Verify exact 97/97 alignment of directly-read Antipodes copies against Kryptos K4
    print("=== 1. Direct Transcription Alignment Verification ===")
    for name, rows in LAYOUTS.items():
        joined = "".join(seg for _, seg in rows)
        matches = sum(1 for a, b in zip(joined, K4_CIPHERTEXT) if a == b)
        assert len(joined) == 97 and joined == K4_CIPHERTEXT, f"Mismatch in {name}"
        lens = [len(seg) for _, seg in rows]
        brks = row_breaks(rows)
        print(f"  {name:22s}: len={len(joined)} matches={matches}/97 | row_lens={lens} | breaks={brks}")

    # 2. Crib row-split comparison
    print("\n=== 2. Crib Row-Placement Across Layouts ===")
    coords_map = {name: layout_coords(rows) for name, rows in LAYOUTS.items()}
    crib_placement: dict[str, Any] = {}
    for name, coords in coords_map.items():
        ene_rows = sorted({coords[p][0] for p in range(21, 34)})
        bc_rows = sorted({coords[p][0] for p in range(63, 74)})
        bc_split = Counter(coords[p][0] for p in range(63, 74))
        crib_placement[name] = {
            "row_breaks": row_breaks(LAYOUTS[name]),
            "ene_rows": ene_rows,
            "bc_rows": bc_rows,
            "bc_counts_by_row": dict(sorted(bc_split.items())),
        }
        print(f"  {name:22s}: ENE rows={ene_rows} | BC rows={bc_rows} ({dict(sorted(bc_split.items()))})")

    # 3. Physical neighbor graph overlap (panel_neighbor_holdout directions)
    print("\n=== 3. Physical-Neighbor Graph Edge Overlap (Kryptos vs Antipodes) ===")
    dirs = {"left": (0, -1), "up": (-1, 0), "up_left": (-1, -1), "up_right": (-1, 1)}
    overlap_report: dict[str, Any] = {}
    for dname, delta in dirs.items():
        e_k = neighbor_edges(coords_map["Kryptos_1990"], delta)
        e_c1 = neighbor_edges(coords_map["Antipodes_Copy1_1997"], delta)
        e_c2 = neighbor_edges(coords_map["Antipodes_Copy2_1997"], delta)
        k_c1 = len(e_k & e_c1)
        k_c2 = len(e_k & e_c2)
        c1_c2 = len(e_c1 & e_c2)
        all3 = len(e_k & e_c1 & e_c2)
        overlap_report[dname] = {
            "edges_kryptos": len(e_k),
            "edges_c1": len(e_c1),
            "edges_c2": len(e_c2),
            "shared_k_c1": k_c1,
            "shared_k_c2": k_c2,
            "shared_c1_c2": c1_c2,
            "shared_all3": all3,
        }
        print(
            f"  {dname:8s}: |K|={len(e_k):2d} |C1|={len(e_c1):2d} |C2|={len(e_c2):2d} | "
            f"K&C1={k_c1:2d} K&C2={k_c2:2d} C1&C2={c1_c2:2d} All3={all3:2d}"
        )

    # 4. Preregistered Test A: Row-phase crib consistency (periods 1..20)
    print("\n=== 4. Preregistered Row-Phase Crib Consistency (periods 1..20) ===")
    phase_report: dict[str, Any] = {}
    for name, coords in coords_map.items():
        min_period_any: dict[str, int | None] = {}
        min_period_zero: dict[str, int | None] = {}
        for aname, alpha in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
            for mode in ("Vigenere", "Beaufort"):
                key = f"{aname}_{mode}"
                m_any = None
                m_zero = None
                for p in range(1, 21):
                    fits, zf = row_phase_fits(coords, alpha, mode, p)
                    if fits > 0 and m_any is None:
                        m_any = p
                    if zf and m_zero is None:
                        m_zero = p
                min_period_any[key] = m_any
                min_period_zero[key] = m_zero
        phase_report[name] = {
            "min_period_any_phase": min_period_any,
            "min_period_zero_phase": min_period_zero,
        }
        print(f"  {name:22s}: min_p(any)={min_period_any} | min_p(zero)={min_period_zero}")

    # 5. Preregistered Test B: Vertical-neighbor coincidence rate vs 1,000 shuffles
    print("\n=== 5. Preregistered Vertical-Neighbor Coincidence Rate (1000 shuffles) ===")
    vert_report: dict[str, Any] = {}
    for name, coords in coords_map.items():
        vr = vertical_coincidence_test(coords, n_shuffles=1000, seed=20261207)
        vert_report[name] = vr
        print(
            f"  {name:22s}: {vr['k4_matches']}/{vr['n_vertical_pairs']} "
            f"(rate={vr['k4_rate']:.4f}, ctrl_mean={vr['ctrl_mean_matches']:.2f}, p={vr['empirical_p_ge']:.5f})"
        )

    payload = {
        "layouts": {
            name: {
                "row_lens": [len(seg) for _, seg in rows],
                "row_breaks": row_breaks(rows),
                "col_starts": [c0 for c0, _ in rows],
                "k4_segments": [seg for _, seg in rows],
            }
            for name, rows in LAYOUTS.items()
        },
        "antipodes_full_rows_read": {
            "copy1": ANTIPODES_C1_FULL_ROWS,
            "copy2": ANTIPODES_C2_FULL_ROWS,
        },
        "crib_placement": crib_placement,
        "neighbor_graph_overlap": overlap_report,
        "row_phase_comparison": phase_report,
        "vertical_coincidence": vert_report,
    }
    out_path = OUT_DIR / "comparison_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved comparison results to {out_path}")


if __name__ == "__main__":
    main()
