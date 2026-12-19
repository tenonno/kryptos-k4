"""H244　位相の連結行列と前後に分離した3区間で、41の分布を検算する。"""

import gzip
import json
from itertools import combinations

import numpy as np

from experiments.width_41.run import (
    AZ,
    CT,
    HERE,
    HIDDEN,
    METHODS,
    PUBLIC,
    SOURCE,
    STYLES,
    N,
    U,
    material,
)
from experiments.width_markov.verify import synthetic


def visible(hidden, key):
    w, starts = STYLES[key]
    out = [AZ] * N
    linked = np.eye(w, dtype=bool)
    for i, j in combinations(PUBLIC, 2):
        if PUBLIC[i] == PUBLIC[j] and CT[i] == CT[j]:
            linked[i % w, j % w] = linked[j % w, i % w] = True
    for s in starts:
        starts_kept = [i for i in range(s, N - 1, 2) if i not in hidden and i + 1 not in hidden]
        for i, j in combinations(starts_kept, 2):
            if CT[i : i + 2] == CT[j : j + 2]:
                for d in range(2):
                    a, b = (i + d) % w, (j + d) % w
                    linked[a, b] = linked[b, a] = True
    for k in range(w):
        linked |= linked[k, :] & linked[:, k, None]
    for i in U:
        if i in hidden:
            continue
        out[i] = "".join(
            x
            for x in AZ
            if all((x == y) == (CT[i] == CT[j]) for j, y in PUBLIC.items() if linked[i % w, j % w])
        )
    return out


def labels():
    bits = {x: (i + 1 + AZ.index(CT[i])) % 2 for i, x in PUBLIC.items()}
    free = sorted(set(AZ) - bits.keys())
    return np.array(
        [
            [bits.get(x, int(x not in extra)) for x in AZ]
            for extra in combinations(free, 13 - list(bits.values()).count(0))
        ]
    )


def predict(m, hidden, allowed, parts):
    pi = m[-1]
    reverse = m[:26].T * pi / pi[:, None]
    mask = {
        i: (parts == ((i + 1 + AZ.index(CT[i])) % 2)) & np.array([x in allowed[i] for x in AZ])
        for i in U
        if i not in hidden
    }

    def flow(ids):
        prob = pi
        for i in ids:
            prob = prob * mask.get(i, 1)
            prob = prob @ reverse
        return prob

    def ending(ids):
        prob = pi
        for i in ids:
            prob = (prob * mask.get(i, 1)) @ m[:26]
        return prob

    start = flow(range(20, -1, -1)).sum(axis=1)
    tail = ending(range(74, N)).sum(axis=1)
    left = ending(range(34, 40))
    right = flow(range(62, 40, -1))
    mass = ((start * tail)[:, None] * left * right / pi * mask.get(40, 1)).sum(axis=0)
    return mass / mass.sum()


def main():
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        examples = json.load(f)["bank"]
    for e in examples:
        synthetic(e)
    m, _ = material()
    eager = json.loads((SOURCE / "results.json").read_text())["actual"]
    data = json.loads((HERE / "results.json").read_text())["actual"]
    parts = labels()
    err = []
    for style in STYLES:
        for k, h in HIDDEN.items():
            alpha = visible(h, style)
            just = [AZ] * N
            if len(alpha[41]) == 1:
                just[41] = alpha[41]
            for label, allowed in zip(METHODS, ([AZ] * N, just, alpha), strict=True):
                p = predict(m, h, allowed, parts)
                original = data[style][k][label]["letters"]
                err.extend(abs(p - [original[x] for x in AZ]).tolist())
                if not h and label == "all":
                    assert all(abs(original[x] - eager[style]["marginal"]["41"][x]) < 1e-11 for x in AZ)
    assert max(err) < 1e-10
    meta = {"entries": len(err), "max_error": max(err), "secret": len(examples)}
    (HERE / "verification.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(meta)


if __name__ == "__main__":
    main()
