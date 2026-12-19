"""Join the final period-12 certificates to the earlier exact K4 calibration grid."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def main():
    previous = load(HERE.parent / "column_constraint_crosscheck" / "final_union_512_after_p11.json")
    last = load(HERE / "results.json")
    assert previous["merged_final"]["canonical"] == {"SAT": 0, "UNSAT": 504, "UNKNOWN": 8}
    assert previous["merged_final"]["full"] == {"SAT": 0, "UNSAT": 756, "UNKNOWN": 12}
    assert last["family"] == "(10, 11) invert=True, P=12"
    remaining = {}
    for row in previous["remaining_unresolved"]:
        assert (row["cal_w1"], row["cal_w2"], row["invert"], row["period"]) == (10, 11, True, 12)
        key = (row["alphabet"], row["mode"], row["sub_on_ct"])
        assert key not in remaining
        remaining[key] = row["covered_schedule_ids"]

    for name in {r["checkpoint"] for r in last["settings"]}:
        rows = [json.loads(line) for line in (HERE / name).read_bytes().splitlines()]
        assert len(rows) == 90 and {r["shard"] for r in rows} == set(range(90))
        assert {(r["a0"], r["a1"]) for r in rows} == {(a,b) for a in range(10) for b in range(10) if a != b}
        assert all(r["period"] == 12 and not any(r["witnesses"]) for r in rows)
    covered_ids = []
    for row in last["settings"]:
        alpha = {"KRY": "KRYPTOS", "STD": "STD"}[row["alphabet"]]
        ids = remaining.pop((alpha, row["mode"], row["sub_on_ct"]))
        assert row["status"] == "UNSAT" and not row["witnesses"] and row["nodes"] > 0
        assert row["shards_completed"] == row["total_shards"] == 90
        assert len(ids) == row["full_grid_mult"]
        covered_ids.extend(ids)
    assert not remaining and len(covered_ids) == len(set(covered_ids)) == 12
    assert all(0 <= n < 768 for n in covered_ids)
    result = {
        "width_pairs": [[7,8], [8,9], [9,10], [10,11]],
        "period_min": 5, "period_max": 12,
        "canonical_unsat": 504 + len(last["settings"]),
        "full_grid_unsat": 756 + len(covered_ids),
        "sat": 0, "unknown": 0,
        "final_12_schedule_ids": sorted(covered_ids),
        "independently_tested_overlap_before_final_pass": previous["counts"]["overlap_certified"],
        "overlap_disagreements": previous["counts"]["disagreements"],
    }
    assert result["canonical_unsat"] == 512 and result["full_grid_unsat"] == 768
    (HERE / "full_union.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("All 512 canonical settings / 768 schedule labels excluded; 0 unknown.")


if __name__ == "__main__":
    main()
