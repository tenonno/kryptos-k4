"""H213　刻字対の辞書と位置の連結で長さを独立に検算する。"""

import json
from collections import defaultdict
from itertools import groupby

from experiments.anchors_extension.run import (
    CODE,
    GRID,
    HERE,
    PICKS,
    PINS,
    SEED,
    conditioned,
    evaluate,
    metrics,
    np,
    nulls,
)
from k4.data import STD_ALPHABET as AZ


def length(set_of_positions):
    ordered = sorted(set_of_positions)
    return max(
        (len(list(items)) for _, items in groupby(enumerate(ordered), key=lambda z: z[1] - z[0])),
        default=0,
    )


def digraph(code, start):
    reverse = defaultdict(set)
    for i in range(start, 96, 2):
        pair = tuple(code[i : i + 2])
        for h in (0, 1):
            if i + h in PINS:
                reverse[pair, h].add(AZ[PINS[i + h]])
    out = {}
    for i in range(start, 96, 2):
        pair = tuple(code[i : i + 2])
        for h in (0, 1):
            s = reverse[pair, h]
            if i + h not in PINS and len(s) == 1:
                out[i + h] = next(iter(s))
    return out


def scalar(code):
    p, q = [digraph(code, j) for j in (0, 1)]
    lens = []
    combos = []
    for name, table in GRID.items():
        direct = {i: choices[code[i]] for i, choices in table.items() if code[i] in choices}
        lens.append(length(direct))
        longest = []
        for add in (p, q):
            mixed = (direct | add).keys() - {i for i, x in direct.items() if i in add and add[i] != x}
            longest.append(length(mixed))
        if name == "progress9":
            narrow = [length(direct), length(p), longest[0], max(longest)]
        combos.append(max(longest))
    return [max(lens), max(length(p), length(q)), *narrow, max(combos)]


def main():
    data = json.loads((HERE / "results.json").read_text())
    rng = np.random.default_rng(SEED)
    shuffled = nulls(rng)
    attempts, given = conditioned(rng)
    assert attempts == data["attempted"]
    assert np.all(given[:, PICKS] == np.array(CODE)[PICKS])
    assert np.all(np.sort(given, axis=1) == sorted(CODE))
    assert np.all(np.sort(shuffled, axis=1) == sorted(CODE))
    for label, rows in [("unconditional", shuffled), ("conditioned", given)]:
        assert metrics(rows, label == "conditioned") == data[label]
    tested = [CODE]
    for rows in (shuffled, given):
        tested.extend(rows[::250])
        for j in range(0, len(rows), 10000):
            chunk = rows[j : j + 10000]
            v = evaluate(chunk, rows is given)[0]
            key = "nine_either" if rows is given else "union"
            tested.extend(chunk[v[key] >= 5][:30])
    summaries = evaluate(np.asarray(tested, np.uint8))[0]
    for group, values in zip(tested, zip(*summaries.values(), strict=True), strict=True):
        assert scalar(group) == list(values)
    print(len(tested), attempts, data["unconditional"]["five"], data["conditioned"]["five"])


if __name__ == "__main__":
    main()
