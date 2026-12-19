"""H212　異なる平文字の割当を別の順に集計して実物の数値を検算。"""

import json
from math import isclose
from pathlib import Path

from experiments.anchors_clusters.verify import FREE, conditions
from experiments.anchors_unseen.verify import check

HERE = Path(__file__).resolve().parent


def calc(positions, k):
    if k == 0:
        return check(positions, 9, [-3, -1, 1, 3])[0]
    if k == 1:
        return check(positions, 9, range(-11, 14, 2))[0]
    return check(positions, 16, [0])[0]


def main():
    obj = json.loads((HERE / "results.json").read_text())
    earlier = json.loads((HERE.parent / "anchors_prose/summary.json").read_text())
    fixed = set(FREE.tolist())
    subset = fixed - {0, 1, 12, 19, *range(34, 46), 77, 82, 92, 93}
    assert len(fixed) == 73 and len(subset) == 53
    errors = []
    for k, name in enumerate(obj["modes"]):
        label = "progress9" if k < 2 else "fixed16"
        hits = next({int(i) - 1 for i in found} for n, _, _, found in conditions() if n == label)
        samples = [fixed, subset, subset | hits, fixed - hits, subset | hits]
        for places, (expected, n) in zip(samples, obj["actual"][k], strict=True):
            assert len(places) == n
            value = calc(places, k)
            assert isclose(value, expected, rel_tol=1e-10)
            errors.append(abs(value / expected - 1))
        t = obj["trials"][name]["natural"]
        assert t["below"][k][1] == earlier[name]["books"][0]["lower"][k]
        assert t["median"][k][1] == earlier[name]["books"][0]["median"][k]
    print(len(errors), max(errors))


if __name__ == "__main__":
    main()
