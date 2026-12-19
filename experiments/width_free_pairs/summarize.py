"""H267　両開始を同じ事前重みで混ぜ、同じ制約をもつ対照と比較。"""

import gzip
import json

from experiments.width_free_pairs.run import AZ, HERE, TARGETS
from experiments.width_parity_pairs.run import summary


def report(rows, tests):
    d = summary(rows, tests)
    p = d["precise"]
    z = sum(v["mean"] for v in p)
    d["second_to_first"] = p[1]["mean"] / p[0]["mean"]
    d["combined"] = {
        str(i): {x: sum(v["marginal"][str(i)][x] * v["mean"] for v in p) / z for x in AZ}
        for i in TARGETS
    }
    return d


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        data = json.load(f)
    assert len(data["records"]) == 204
    out = report(data["records"], data["secrets"])
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out["second_to_first"], out["shuffle"])
    for case in out["precise"] + [{"marginal": out["combined"]}]:
        print(case.get("mean"), case.get("stderr"))
        for j, goal in enumerate("ANST", 41):
            v = case["marginal"][str(j)]
            print(
                j,
                sorted(v.items(), key=lambda p: -p[1])[:2],
                v[goal],
                1 + sum(w > v[goal] + 1e-12 for w in v.values()),
            )


if __name__ == "__main__":
    main()
