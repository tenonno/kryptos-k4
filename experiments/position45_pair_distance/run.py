"""同じ平文対を置く場合の9列と周期16の最小相違数を求める。"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.position45_distance.solve import solve
from experiments.position45_free_order.run import ORBITS

HERE = Path(__file__).resolve().parent
SEED = 18445


def compute(ct, m, seed):
    report, proofs = {}, {}
    for k, (word, aliases) in enumerate(ORBITS.items()):
        row, example = solve(ct, m, True, seed + k, word)
        if example:
            proofs[word] = example
        if row["status"] != "contradiction":
            report[word] = dict(group=aliases, **row)
    return report, proofs


def main():
    source = json.loads((HERE.parent / "position45_distance/results.json").read_text("utf8"))
    reports, library = {}, {}
    for j in [0, 16, 17, 18, 19]:
        ct = source[j]["cipher"]
        for m in ("nine", "small"):
            key = str(j) + "_" + m
            report, proofs = compute(ct, m, SEED + j * 1000)
            stats = Counter()
            by_diff = defaultdict(list)
            for name, row in report.items():
                cols = str(row.get("upper", row["status"]))
                stats[cols] += len(row["group"])
                if row["status"] == "exact":
                    by_diff[str(row["diff"])].append(name)
            reports[key] = {"cipher": ct, "counts": stats, "results": report}
            library[key] = proofs
            print(key, stats, dict(by_diff) if j == 0 else "", flush=True)
    for name, obj in [("results", reports), ("examples", library)]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
