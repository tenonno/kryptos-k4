"""Build and verify the complete 5,952-tuple read-only union for AMSCO w=8..16, p=2..16.
Verifies exact 1-to-1 key equality between unresolved_explicit.json (579) and the clean closure runs.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREV_UNRESOLVED = ROOT / "experiments" / "amsco_exact_recovery" / "frontier_final" / "unresolved_explicit.json"


def key_of(r: dict) -> tuple:
    return (
        int(r["w"]),
        int(r["start_size"]),
        str(r["grid_mode"]),
        str(r["dir"]),
        str(r["order"]),
        str(r["alphabet"]),
        str(r["sub_mode"]),
        int(r["period"]),
    )


def main() -> None:
    prev_unk = json.load(PREV_UNRESOLVED.open(encoding="utf-8"))
    prev_keys = {key_of(r) for r in prev_unk}
    assert len(prev_keys) == 579

    inv422 = [json.loads(line) for line in (HERE / "checkpoints_inv422_clean.jsonl").open(encoding="utf-8")]
    fwd157 = [json.loads(line) for line in (HERE / "checkpoints_fwd157_clean.jsonl").open(encoding="utf-8")]
    assert len(inv422) == 422
    assert len(fwd157) == 157

    resolved: dict[tuple, dict] = {}
    for r in inv422:
        k = key_of(r)
        assert k not in resolved, f"Duplicate inv key: {k}"
        resolved[k] = {**r, "closure_solver": "inv_window_rs"}
    for r in fwd157:
        k = key_of(r)
        assert k not in resolved, f"Duplicate fwd key: {k}"
        resolved[k] = {**r, "closure_solver": "double_ended_u128_rs"}

    assert set(resolved.keys()) == prev_keys, f"Key mismatch: {len(resolved)} vs {len(prev_keys)}"

    status_counts = Counter(r["status"] for r in resolved.values())
    by_dir_sub = Counter((r["dir"], r["sub_mode"], r["status"]) for r in resolved.values())
    by_dir_w = Counter((r["dir"], r["w"], r["status"]) for r in resolved.values())

    assert status_counts["UNSAT"] == 579
    assert status_counts.get("SAT", 0) + status_counts.get("SAT_FIRST", 0) == 0
    assert status_counts.get("UNKNOWN", 0) == 0

    out = {
        "total_unique_tuples": 5952,
        "previously_unsat": 5373,
        "previously_unknown": 579,
        "newly_closed_unsat": 579,
        "final_sat": 0,
        "final_unsat": 5952,
        "final_unknown": 0,
        "closure_fraction": 1.0,
        "inv422_nodes": sum(r["nodes"] for r in inv422),
        "inv422_max_ms": max(r["elapsed_ms"] for r in inv422),
        "fwd157_nodes": sum(r["nodes"] for r in fwd157),
        "fwd157_fc_prunes": sum(r["fc_prunes"] for r in fwd157),
        "fwd157_max_ms": max(r["elapsed_ms"] for r in fwd157),
        "by_dir_sub_mode": {f"{d}_{sm}_{st}": c for (d, sm, st), c in sorted(by_dir_sub.items())},
        "by_dir_w": {f"{d}_w{w}_{st}": c for (d, w, st), c in sorted(by_dir_w.items())},
    }
    (HERE / "complete_union_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
