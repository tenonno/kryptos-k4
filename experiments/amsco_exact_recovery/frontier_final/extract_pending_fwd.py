"""Extract exact still-unknown fwd tuples across w=12..16, p=2..16 from
frontier/ and frontier_fc/ without touching inv or redoing resolved tuples.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
FRONTIER_DIR = ROOT / "experiments/amsco_exact_recovery/frontier"
FC_DIR = ROOT / "experiments/amsco_exact_recovery/frontier_fc"
FINAL_DIR = ROOT / "experiments/amsco_exact_recovery/frontier_final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)


def tuple_key(r: dict) -> tuple:
    return (
        r["w"],
        r["start_size"],
        r["grid_mode"],
        r["dir"],
        r["order"],
        r["alphabet"],
        r["sub_mode"],
        r["period"],
    )


def main() -> None:
    # 1. Load all frontier results (w=12..16, p=2..16)
    status_map: dict[tuple, dict] = {}
    for w in (12, 13, 14, 15, 16):
        data = json.loads((FRONTIER_DIR / f"k4_w{w}_p2_16.json").read_text(encoding="utf-8"))
        for r in data["results"]:
            status_map[tuple_key(r)] = {
                "status": r["status"],
                "source": f"frontier/k4_w{w}_p2_16.json",
            }

    # 2. Overlay frontier_fc resolved slices (all 176 were exact UNSAT)
    fc_slices = [
        (13, {16}),
        (14, {9, 11, 12}),
        (15, {9, 10}),
        (16, {8}),
    ]
    fc_ckpt = json.loads((FC_DIR / "fc_checkpoint.json").read_text(encoding="utf-8"))
    assert all(s["sat"] == 0 and s["unknown"] == 0 for s in fc_ckpt["k4_predeclared_subset"])
    for k, v in list(status_map.items()):
        w, _, _, d, _, _, _, p = k
        if d == "fwd":
            for sw, sps in fc_slices:
                if w == sw and p in sps:
                    status_map[k] = {
                        "status": "UNSAT",
                        "source": "frontier_fc/fc_checkpoint.json",
                    }

    # 3. Extract ONLY still-unknown fwd tuples
    pending_fwd = [k for k, v in status_map.items() if k[3] == "fwd" and v["status"] == "UNKNOWN"]
    pending_inv = [k for k, v in status_map.items() if k[3] == "inv" and v["status"] == "UNKNOWN"]

    # Order pending_fwd by estimated tractability: (w + p, w, p, ...)
    pending_fwd.sort(key=lambda k: (k[0] + k[7], k[0], k[7], k[1], k[2], k[4], k[5], k[6]))

    tsv_lines = []
    for k in pending_fwd:
        w, s, gm, d, order, alpha, sm, p = k
        tsv_lines.append(f"{w}\t{s}\t{gm}\t{order}\t{alpha}\t{sm}\t{p}")

    out_tsv = FINAL_DIR / "pending_fwd_jobs.tsv"
    out_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    # Print breakdown
    by_wp: dict[tuple[int, int], int] = {}
    for k in pending_fwd:
        by_wp[(k[0], k[7])] = by_wp.get((k[0], k[7]), 0) + 1
    print(f"Total tuples in frontier: {len(status_map)}")
    print(f"Pending still-UNKNOWN fwd tuples: {len(pending_fwd)}")
    print(f"Pending still-UNKNOWN inv tuples (untouched): {len(pending_inv)}")
    print("Breakdown of pending fwd by (w, p) in execution order:")
    seen = []
    for k in pending_fwd:
        wp = (k[0], k[7])
        if wp not in seen:
            seen.append(wp)
            print(f"  w={wp[0]} p={wp[1]}: {by_wp[wp]} tuples")


if __name__ == "__main__":
    main()
