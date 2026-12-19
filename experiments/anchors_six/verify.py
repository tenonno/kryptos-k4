"""H224　末尾指定の英文計算と1,716分割の列挙で D と ST の重みの比を調べる。"""

import json
from functools import cache
from itertools import combinations
from pathlib import Path

from experiments.anchors_blind_pair.marginal import CT, PUBLIC
from experiments.anchors_blind_pair.verify import calculate
from experiments.anchors_our_plan.language import AZ, GRID, HOLES, encode, np, train
from experiments.anchors_words.run import read_books

HERE = Path(__file__).resolve().parent
Q = [(i + 1 + AZ.index(x)) % 2 for i, x in enumerate(CT)]
assert all(Q[i] for i in (*HOLES, 42)) and not Q[43]


def masks():
    forced = {x for i, x in PUBLIC.items() if Q[i]}
    spare = sorted(set(AZ) - set(PUBLIC.values()))
    sets = [forced.union(chosen) for chosen in combinations(spare, 13 - len(forced))]
    assert len(sets) == 1716
    masks = np.array([sum(1 << AZ.index(x) for x in g) for g in sets])
    words, idx = np.unique(np.bitwise_or.reduce(1 << GRID.astype(np.int64)), return_inverse=True)
    return (words[None, :] & masks[:, None]) == words, idx, masks


@cache
def assigned(i, key, name):
    # 公開文字・追加文字を直接表に写す。先に出力を戻して法26の対応を照合する。
    original = tuple((j, x) for j, x in PUBLIC.items() if j % 9 == i % 9)
    score = []
    for step in range(1, 26, 2):
        if name == "small" and 3 < step < 23:
            continue

        def consistent(pairs, d=step):
            points = {(x, (AZ.index(CT[h]) - d * (h // 9)) % 26) for h, x in pairs}
            return len(dict(points)) == len(points) == len({y for x, y in points})

        if not consistent(original):
            continue
        if not consistent(original + key):
            score.append(0.0)
            continue
        p = 1.0
        for q in (0, 1):
            seen = {x for j, x in original if Q[j] == q}
            added = {x for j, x in key if Q[j] == q} - seen
            for k in range(len(added)):
                p /= 13 - len(seen) - k
        score.append(p)
    return sum(score) / len(score)


@cache
def tri(name):
    v = np.ones(GRID.shape[1])
    for j, i in enumerate(HOLES[1:], 1):
        v *= np.array([assigned(i, ((i, x),), name) for x in AZ])[GRID[j]]
    return v


def main():
    actual = json.loads((HERE / "results.json").read_text())["trials"][0]["scores"]
    refs = {"ST", *("D" + x for x in AZ)}
    model, _ = train(read_books(), False)
    compatible, lookup, sets = masks()
    saved = {k: {} for k in actual}
    for suffix in sorted(refs):
        a, b = suffix
        selected = ((sets & (1 << AZ.index(a))) != 0) & ((sets & (1 << AZ.index(b))) == 0)
        if not np.any(selected):
            continue
        admissible = compatible[selected].sum(axis=0)[lookup] / len(sets)
        lang = calculate(model, suffix) * admissible
        for name in actual:
            mass = lang
            if name != "parity":
                leg = np.array([assigned(34, ((34, x), (43, b)), name) for x in AZ])[GRID[0]]
                mass = lang * leg * tri(name) * assigned(42, ((42, a),), name)
            saved[name][suffix] = mass.sum()
            if suffix == "ST":
                seq = mass.reshape(26, -1).sum(axis=0)
                for key, jump, index in [
                    ("st_and_urp", 26**3, encode("URP")),
                    ("st_and_p", 26, AZ.index("P")),
                ]:
                    val = seq[index::jump].sum() / seq.sum()
                    assert abs(val - actual[name][key] / actual[name]["43-44"]["prob"]) < 1e-10
    for name, row in saved.items():
        ds = sum(n for s, n in row.items() if s[0] == "D")
        ref = actual[name]
        relative = (ds / row["ST"]) / (ref["43"]["prob"] / ref["43-44"]["prob"])
        print(name, len(row), ds / row["ST"], abs(relative - 1))
        assert abs(relative - 1) < 1e-10
        for pair, p in ref["43-44"]["leaders"].items():
            if pair.startswith("D"):
                assert abs(row[pair] / ds - p / ref["43"]["prob"]) < 1e-10


if __name__ == "__main__":
    main()
