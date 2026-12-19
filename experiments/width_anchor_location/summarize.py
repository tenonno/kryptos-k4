"""H265　同一の入替集合で位置の予測と平文字の周辺分布を集計。"""

import gzip
import json
from collections import Counter
from math import hypot

from experiments.width_anchor_location.run import AZ, HERE

TARGETS = {14: "T", 41: "A", 42: "N", 43: "S", 44: "T"}


def combine(cases):
    a = cases[0]["answer"]
    locations = sorted(map(int, cases[0]["cells"]))
    n = len(cases)
    cells = {i: [r["cells"][str(i)] for r in cases] for i in locations}
    avg = {j: sum(y["ratio"] for y in z) / n for j, z in cells.items()}
    se = {j: hypot(*(y["se"] for y in z)) / n for j, z in cells.items()}
    norm = sum(avg.values())
    positions = []
    for site in sorted(locations, key=avg.get, reverse=True):
        prob = avg[site] / norm
        positions.append(
            {
                "site": site,
                "relative": avg[site],
                "error": se[site],
                "p": prob,
                "gain": prob * len(locations),
            }
        )
    marg = {}
    for i, goal in TARGETS.items():
        weights = {
            x: sum(z["ratio"] * z["marginal"][str(i)][x] for row in cells.values() for z in row)
            / (norm * n)
            for x in AZ
        }
        assert abs(sum(weights.values()) - 1) < 1e-10
        best = max(weights, key=weights.get)
        marg[str(i)] = {
            "goal": goal,
            "p": weights[goal],
            "best": best,
            "top": weights[best],
            "dist": weights,
        }
    return {
        "anchor": cases[0]["anchor"],
        "actual": a,
        "locations": positions,
        "rank": 1 + sum(c > avg[a] for c in avg.values()),
        "predictions": marg,
    }


def analyze(rows):
    data = []
    for s in [0, 1]:
        main = [r for r in rows if r["s"] == s and r["kind"] == "actual"]
        fine = [r for r in rows if r["s"] == s and r["kind"] == "precise"]
        group = [r for r in rows if r["s"] == s and r["kind"] == "synthetic"]
        ok = [r for r in group if r["status"] == "ok"]
        control = {
            "statuses": dict(Counter(r["status"] for r in group)),
            "top": sum(r["best"] for r in ok),
            "expected": sum(1 / r["n"] for r in ok),
            "above_one": sum(r["gain"] > 1 for r in ok),
            "pass": sum(r["gain"] >= 3 and r["best"] for r in ok),
            "mean_gain": sum(r["gain"] for r in ok) / len(ok),
        }
        data.append(
            {
                "primary": combine(main),
                "precise": combine(fine),
                "individual": [[r["rank"], r["gain"]] for r in fine],
                "control": control,
            }
        )
    return data


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == 54
    summary = analyze(rows)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    for row in summary:
        print(row["individual"], row["control"])
        for category in ["primary", "precise"]:
            c = row[category]
            print(
                c["rank"], [(j["site"], round(j["p"], 5), round(j["error"], 4)) for j in c["locations"]]
            )
            print(
                [
                    (i, v["best"], round(v["top"], 4), round(v["p"], 4))
                    for i, v in c["predictions"].items()
                ]
            )


if __name__ == "__main__":
    main()
