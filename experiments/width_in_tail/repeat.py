"""短窓での上昇を78の一致だけと、その両脇の英語とに分ける。"""

from collections import Counter
from types import SimpleNamespace

import numpy as np

from .common import AZ, GROUPS, IN, save, sources
from .model import Solver
from .run import ranking
from .short import shorten
from .verify import load, memberships


def main():
    books = sources()
    data = load("all.json.gz")
    outputs = {}
    subset = {}
    for g, book in books.items():
        assert np.array_equal(book.tail[:, 3], book.tail[:, 8])
        idx = np.zeros(len(book.tail), dtype=np.int32)
        for j in range(6, 10):
            idx = idx * 26 + book.tail[:, j]
        counts = np.bincount(idx, minlength=26**4)
        subset[g] = SimpleNamespace(context=counts)
    for mode, rows in load("inputs.json").items():
        outputs[mode] = {}
        for name, (c, _) in rows.items():
            trial = data[mode][name]
            if trial["reason"]:
                continue
            s = Solver(c, mode)
            assert s.bits[77] == s.bits[93] and s.opts[77] == s.opts[93]
            selectors, _ = memberships(c)
            left, right = selectors[91], selectors[94]
            output = outputs[mode][name] = {}
            pairs = trial[GROUPS[0]]["pair"]["weights"]
            for g in GROUPS:
                values = shorten(s, pairs, subset[g], False)
                output[g] = ranking(values)
                # 元の窓を改めて文字位置別に選び、全分割の共通部分を数える。
                a = books[g].tail[:, 6:10]
                use = np.ones(len(a), dtype=bool)
                for k, j in enumerate(range(91, 95)):
                    use &= np.array([x in s.opts[j] for x in AZ])[a[:, k]]
                check = Counter()
                for l, b, d, r in a[use].tolist():
                    pair = AZ[b] + AZ[d]
                    if pair in pairs:
                        check[pair] += (
                            left[l]
                            & selectors[92][b]
                            & selectors[93][d]
                            & selectors[77][d]
                            & right[r]
                        ).bit_count()
                assert +check == values
            if name == "actual":
                for g in GROUPS:
                    print(mode, g)
                    for label, score in [
                        ("short4", trial[g]["short4"]),
                        ("short5", output[g]),
                        ("short7", trial[g]["short7"]),
                    ]:
                        w = score["weights"]
                        end = sum(v for x, v in w.items() if x[1] == IN[1])
                        print(
                            label,
                            score["mass_IN"],
                            end / score["total"],
                            score["top"][0][0],
                            flush=True,
                        )
    save("repeat.json.gz", outputs)
    save("repeat.json", {mode: v["actual"] for mode, v in outputs.items()})


if __name__ == "__main__":
    main()
