"""H222　右側の候補を固定する計算で、43の首位とSTの重みを検査する。"""

import json
from itertools import combinations

from experiments.anchors_blind_pair.marginal import CT, HERE, PINS, PUBLIC
from experiments.anchors_our_plan.language import (
    AZ,
    GRID,
    HOLES,
    START,
    encode,
    joint,
    np,
    train,
)
from experiments.anchors_words.run import read_books


def eligibility():
    # 4文字に必要な偶奇が実物では全て同じ。13文字の側を列挙する。
    odd = {x for i, x in PUBLIC.items() if (i + 1 + AZ.index(CT[i])) % 2}
    assert all((i + 1 + AZ.index(CT[i])) % 2 for i in HOLES)
    seen = set(PUBLIC.values())
    spare = sorted(set(AZ) - seen)
    masks = np.array(
        [sum(1 << AZ.index(x) for x in odd.union(c)) for c in combinations(spare, 13 - len(odd))],
        dtype=np.int64,
    )
    assert len(masks) == 1716
    required = np.bitwise_or.reduce(1 << GRID.astype(np.int64))
    words, inv = np.unique(required, return_inverse=True)
    counts = [np.count_nonzero((masks & v) == v) for v in words]
    return np.asarray(counts)[inv] / len(masks)


def output_prior(k):
    # 条件に合う全送りで、対象文字を使った場合に刻字を再現する確率。
    w = np.ones(GRID.shape[1])
    for j, i in enumerate(HOLES):
        known = [a for a in PUBLIC if a % 9 == i % 9]
        valid = []
        for d in range(1, 26, 2):
            if k == "small" and min(d, 26 - d) > 3:
                continue
            pairs = {(PUBLIC[a], (AZ.index(CT[a]) + (i - a) // 9 * d) % 26) for a in known}
            table = dict(pairs)
            if len(table) != len(pairs) or len(set(table.values())) != len(table):
                continue
            occupied = sum((i + 1 + y) % 2 for y in table.values())

            def rate(x, table=table, occupied=occupied, i=i):
                if x in table:
                    return float(table[x] == AZ.index(CT[i]))
                return float(AZ.index(CT[i]) not in table.values()) / (13 - occupied)

            valid.append([rate(x) for x in AZ])
        w *= np.mean(valid, axis=0)[GRID[j]]
    return w


def calculate(model, suffix):
    pins = PINS | dict(enumerate(suffix, 42))
    # 正規化を戻す係数は文字をすべて隠した遷移で求める。
    v = np.zeros(model.n)
    for h, value in model.visible("".join(PINS[i] for i in range(START, 34))).items():
        v[h] = value
    for i in range(34, 42 + len(suffix)):
        v = model.advance(v, pins.get(i))
    return joint(model, pins, end=42 + len(suffix)).sum(axis=0) * v.sum()


def main():
    doc = json.loads((HERE / "results.json").read_text())
    model, _ = train(read_books(), False)
    admitted = eligibility()
    front = calculate(model, "")
    closed = calculate(model, "ST")
    first = calculate(model, "D")
    diffs = []
    for name, row in doc["actual"].items():
        weights = np.ones_like(admitted) if name == "english" else admitted.copy()
        if name in ("small", "all"):
            weights *= output_prior(name)
        total = front @ weights
        groups = (front * weights / total).reshape(26, -1)
        tri = groups.sum(axis=0)
        for key, values in [
            ("35", groups.sum(axis=1)),
            ("37-39", tri),
            ("39", tri.reshape(-1, 26).sum(axis=0)),
        ]:
            for word, target in row[key]["leaders"].items():
                diffs.append(abs(values[encode(word)] - target))
        pair = (closed * weights / total).reshape(26, -1).sum(axis=0)
        diffs.extend(
            [
                abs(row["43-44"]["mass"] - pair.sum()),
                abs(row["p_st"] - pair[AZ.index("P") :: 26].sum()),
                abs(row["urp_st"] - pair[encode("URP")]),
                abs(row["43"]["leaders"]["D"] - first @ weights / total),
            ]
        )
    print(len(diffs), max(diffs))
    assert max(diffs) < 1e-11


if __name__ == "__main__":
    main()
