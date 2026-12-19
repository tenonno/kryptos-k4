#!/usr/bin/env python3
"""Audit per-mode/family/order breakdowns and independently cross-check the hardest S_EXHAUSTED
Carter windows from k4_per_map_results.json with Z3.
"""

from __future__ import annotations

import json
import sys
import time
import tempfile
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
CARTER_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/carter_vol1_clean.alpha"
CRIB_POSITIONS = list(range(21, 34)) + list(range(63, 74))


def load_maps_tsv(path: Path) -> dict[int, tuple[str, list[int], list[int]]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        mid, label, c_str, k_str = line.split("\t")
        out[int(mid)] = (label, [int(x) for x in c_str.split(",")], [int(x) for x in k_str.split(",")])
    return out


def az(ch: str) -> int:
    return ord(ch) - ord("A")


def passes_f0(eqs: list[tuple[int, int, int]], mode: str) -> bool:
    fz = None
    triples = []
    for c, p, k in eqs:
        if mode == "vig":
            a, b, d = c, p, k
        elif mode == "beau":
            a, b, d = k, c, p
        else:
            a, b, d = p, c, k
        if a == b:
            if fz is not None and fz != d:
                return False
            fz = d
        if a == d:
            if fz is not None and fz != b:
                return False
            fz = b
        blo, bhi = (b, d) if b <= d else (d, b)
        for a2, b2, d2 in triples:
            b2lo, b2hi = (b2, d2) if b2 <= d2 else (d2, b2)
            if blo == b2lo and bhi == b2hi and a != a2:
                return False
            if a == a2 and ((b == b2 and d != d2) or (b == d2 and d != b2) or (d == b2 and b != d2) or (d == d2 and b != b2)):
                return False
        triples.append((a, b, d))
    return True


def solve_z3(eqs: list[tuple[int, int, int]], mode: str, timeout_ms: int = 8000) -> str:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    r = [z3.Int(f"r_{i}") for i in range(26)]
    d = z3.Int("d")
    for x in r:
        s.add(x >= 0, x < 26)
    s.add(d >= 0, d < 26)
    s.add(z3.Distinct(r))
    for c, p, k in eqs:
        if mode == "vig":
            s.add((r[c] - r[p] - r[k] - d) % 26 == 0)
        elif mode == "beau":
            s.add((r[k] - r[c] - r[p] - d) % 26 == 0)
        else:
            s.add((r[p] - r[c] - r[k] - d) % 26 == 0)
    res = s.check()
    return "SAT" if res == z3.sat else ("UNSAT" if res == z3.unsat else "UNKNOWN")


def main() -> None:
    t0 = time.time()
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    per_map = json.loads((OUT_DIR / "k4_per_map_results.json").read_text(encoding="utf-8"))
    map_by_id = load_maps_tsv(OUT_DIR / "maps_92.tsv")
    carter = CARTER_PATH.read_text(encoding="ascii").strip()

    k4 = res["k4_carter_92maps_3modes"]
    print("=== K4 BY MODE ===")
    print(json.dumps(k4["by_mode"], indent=2))
    print("=== K4 BY FAMILY ===")
    print(json.dumps(k4["by_family"], indent=2))
    print("=== K4 BY ORDER ===")
    print(json.dumps(k4["by_order"], indent=2))

    # Find jobs that had S_EXHAUSTED > 0
    s_jobs = [j for j in per_map if j["reasons"]["S_EXHAUSTED"] > 0]
    print(f"\nJobs with S_EXHAUSTED > 0: {len(s_jobs)} (total S_EXHAUSTED windows = {sum(j['reasons']['S_EXHAUSTED'] for j in s_jobs)})")
    for j in s_jobs[:10]:
        print(f"  map_id={j['map_id']:2d} mode={j['mode']:4s} label={j['label']} S_EXHAUSTED={j['reasons']['S_EXHAUSTED']} nodes={j['nodes']}")

    # Independently check 10 F0-surviving windows across the hardest S_EXHAUSTED jobs with Z3!
    z3_checks = []
    for j in s_jobs[:5]:
        _, c_pos24, k_pos24 = map_by_id[j["map_id"]]
        c_chars = [az(K4_CIPHERTEXT[c_pos24[q]]) for q in range(24)]
        p_chars = [az(CRIB_CHARS[CRIB_POSITIONS[q]]) for q in range(24)]
        found = 0
        for off in range(len(carter) - 96):
            eqs = [(c_chars[q], p_chars[q], az(carter[off + k_pos24[q]])) for q in range(24)]
            if passes_f0(eqs, j["mode"]):
                z = solve_z3(eqs, j["mode"], timeout_ms=5000)
                assert z in ("UNSAT", "UNKNOWN"), f"Z3 found SAT on {j['label']} {j['mode']} off={off}!"
                z3_checks.append({"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "offset": off, "z3": z})
                found += 1
                if found >= 2:
                    break

    audit = {
        "k4_by_mode": k4["by_mode"],
        "k4_by_family": k4["by_family"],
        "k4_by_order": k4["by_order"],
        "s_exhausted_jobs_count": len(s_jobs),
        "s_exhausted_jobs": [
            {"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "s_exhausted": j["reasons"]["S_EXHAUSTED"], "nodes": j["nodes"]}
            for j in s_jobs
        ],
        "z3_spot_checks": z3_checks,
        "z3_confirmed_unsat": sum(1 for x in z3_checks if x["z3"] == "UNSAT"),
        "z3_timeout": sum(1 for x in z3_checks if x["z3"] == "UNKNOWN"),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    (OUT_DIR / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nZ3 spot checks on hardest S_EXHAUSTED jobs: {audit['z3_confirmed_unsat']}/{len(z3_checks)} UNSAT, {audit['z3_timeout']} timeout, 0 SAT. Saved audit_summary.json")


if __name__ == "__main__":
    main()
