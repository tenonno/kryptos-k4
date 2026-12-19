"""H206　列ごとに採点位置を抜いて再計算し、散文の暗号文を照合する。"""

import json
from hashlib import sha256
from random import Random

from experiments.anchors_influence.run import HERE, SEED, corpus, plant, shuffle
from experiments.anchors_prose.run import samples
from experiments.anchors_unseen.run import CODE, MAIN, NAMES, mass, plan, score


def main():
    obj = json.loads((HERE / "results.json").read_text())
    sources = list(corpus())
    seen = {(name, i) for name, i, _ in sources}
    assert len(seen) == 7168 and not seen.intersection((n, k) for n, k, _ in samples())
    errors = []
    for k, name in enumerate(NAMES):
        rep = obj["actual"][name]
        results = obj["experiments"][name]
        for entry in rep["columns"]:
            keep = [i for i in MAIN if i + 1 not in entry["positions"]]
            trial = score(CODE, plan(k, keep), mass(keep).sum())[0]
            errors.append(abs(rep["overall"] / trial - entry["ratio"]))
        positive = results["results"][name]["positive"]
        assert sum(positive["by_book"]) == positive["lower"][0]
        check = sha256()
        for t, (_, _, sample) in enumerate(sources):
            seed = SEED + 100000 * k + t * 3 + 1
            code = plant(sample, k, seed)
            neg = shuffle(code, Random(seed + 1))
            assert sorted(code) == sorted(neg)
            assert all(a % 2 == b % 2 for a, b in zip(code, neg, strict=True))
            assert all(neg[i] == y for i, y in enumerate(code) if i not in MAIN)
            check.update(bytes(code + neg))
        assert check.hexdigest() == results["sha256"]
    assert max(errors) < 1e-12
    print(3 * len(sources), len(errors), max(errors))


if __name__ == "__main__":
    main()
