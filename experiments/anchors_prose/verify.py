"""H203　全暗号文の再生、集計と抜き取り得点の照合。"""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from statistics import median

from experiments.anchors_prose.run import (
    CODE,
    HERE,
    NAMES,
    SEED,
    evaluate,
    plant,
    samples,
)


def main():
    data = json.loads((HERE / "results.json").read_text())
    short = json.loads((HERE / "summary.json").read_text())
    assert short == data["summary"]
    source = list(samples())
    assert data["actual"] == evaluate(CODE, SEED)
    assert [(book, pos + 1) for book, pos, _ in source] == list(map(tuple, data["positions"]))
    ids = Counter(book for book, _, _ in source)
    assert ids.pop("K3") == 240 and len(ids) == 8 and set(ids.values()) == {128}
    seen = 0
    checks = 0
    by_book = defaultdict(list)
    for k, mode in enumerate(NAMES):
        summary = short[mode]
        values = data["scores"][mode]
        buffer = bytearray()
        selected = set()
        for i, (book, _, sample) in enumerate(source):
            seed = SEED + 100000 * k + 3 * i + 1
            code = plant(sample, k, seed)
            seen += 1
            buffer.extend(code)
            if book not in selected:
                assert evaluate(code, seed + 1) == values[i]
                selected.add(book)
                checks += 1
        assert sha256(buffer).hexdigest() == summary["sha256"]
        for section, sub in [("K3", values[1024:]), ("books", values[:1024])]:
            for j, (bench, ranks) in enumerate(data["actual"]):
                section_summary = summary[section][j]
                for t in range(3):
                    x = [row[j][0][t] for row in sub]
                    y = [row[j][1][t] for row in sub]
                    assert sum(v <= bench[t] + 1e-12 for v in x) == section_summary["lower"][t]
                    assert sum(v >= ranks[t] for v in y) == section_summary["similar_rank"][t]
                    assert median(x) == section_summary["median"][t]
                    assert (
                        sum(row[j][0].index(max(row[j][0])) == t for row in sub)
                        == section_summary["first"][t]
                    )
                    assert isclose(
                        sum(19 - v for v in y) / (len(sub) * 19), section_summary["strict_wins"][t]
                    )
        for book in ids:
            block = [values[i][0][0][k] for i, (name, _, _) in enumerate(source) if name == book]
            by_book[book].append(sum(v <= data["actual"][0][0][k] + 1e-12 for v in block))
    print(seen, checks, dict(by_book))


if __name__ == "__main__":
    main()
