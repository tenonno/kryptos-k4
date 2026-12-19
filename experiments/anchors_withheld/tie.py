"""H232 補足。43は隠したまま、44の刻字を戻したときの A と T の比を比較。"""

import json
from math import isclose
from pathlib import Path

from experiments.anchors_six.run import (
    AZ,
    ELIGIBLE,
    SIDES,
    column,
    joint_table,
    np,
    samples,
)

HERE = Path(__file__).resolve().parent
A, T = map(AZ.index, "AT")
assert SIDES[A] == SIDES[T] == 0


def inspect_column(code, k):
    # 35が奇数、44が偶数なら第8列で使用する表の行は別々。
    joint = joint_table(code, k)
    first = np.array(column(k, 34, code[34]))
    factor = np.array(column(k, 43, code[43]))
    assert isclose(factor[A], factor[T]) and factor[T] > 0
    allowed = np.outer(ELIGIBLE[1], ELIGIBLE[0]) & ~np.eye(26, dtype=bool)
    assert np.allclose(first[ELIGIBLE[1]], 1 / 13)
    assert np.allclose(joint[allowed], np.outer(first, factor)[allowed], atol=1e-15, rtol=0)
    return factor


def main():
    doc = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    output = []
    for j, (label, code, _, idx) in enumerate(samples()):
        q, r = (35 + code[34]) % 2, (44 + code[43]) % 2
        for k, mode in enumerate(("small", "all")):
            factor = inspect_column(code, k) if (q, r) == (1, 0) else None
            for name, records in doc.items():
                row = records[j]
                assert (row["origin"], row["index"]) == (label, idx)
                w = row["weights"][mode]["after"]["44"]
                ratio = w["T"] / w["A"] if r == 0 else None
                result = {
                    "trial": j,
                    "source": name,
                    "mode": mode,
                    "q35": q,
                    "q44": r,
                    "T_over_A": ratio,
                }
                if factor is not None:
                    upper = {x: float(w[x] * factor[i]) for i, x in enumerate(AZ) if ELIGIBLE[0, i]}
                    assert isclose(upper["T"] / upper["A"], ratio)
                    known = {x: score for x, score in upper.items() if AZ.index(x) in SIDES}
                    leader = max(known, key=known.get)
                    rivals = [x for x in upper if x != leader and upper[x] >= known[leader]]
                    result.update(
                        fixed_group_best=leader,
                        possible_rivals=rivals,
                        T_A_factor=float(factor[A]),
                        bounds=upper,
                    )
                    if j == 0:
                        print(name, mode, round(ratio, 4), leader, rivals)
                output.append(result)
    assert len(output) == 72
    (HERE / "tie.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
