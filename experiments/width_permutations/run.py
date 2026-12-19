"""H237　前半で偶奇を保つ全配置の順位を、反復や中央5文字の条件別に数える。"""

import json
from collections import Counter
from itertools import permutations
from pathlib import Path
from random import Random

import numpy as np

from experiments.width_reverse.run import AZ, CODE, B, F, N, P, fit

HERE = Path(__file__).resolve().parent
SEED = 23709
FRONT = sorted(F)
LEFT, RIGHT = FRONT[:4], FRONT[-4:]
BOTH = LEFT + RIGHT
MIDDLE = FRONT[4:-4]
assert [P[i] for i in LEFT] == [P[i] for i in RIGHT]
CROSS = [(i, j) for i in MIDDLE for j in B if (j - i) % 9 == 0 and P[i] == P[j]]
assert len(CROSS) == 1
SIGNS = (-3, -1, 1, 3)
REGIONS = {
    "all": FRONT,
    "edges": BOTH,
    "middle": MIDDLE,
    "no_left": MIDDLE + RIGHT,
    "no_right": LEFT + MIDDLE,
}
EPS = 1e-11


def signature(code):
    return [
        sorted(Counter(code[i] for i in zone if code[i] % 2 == bit).values())
        for zone in (FRONT, BOTH, MIDDLE)
        for bit in (0, 1)
    ]


def positive():
    rng = Random(SEED)
    tags = {x: (CODE[i] + i + 1) % 2 for i, x in P.items()}
    other = sorted(set(AZ) - set(tags))
    ones = set(rng.sample(other, 13 - sum(tags.values())))
    tags.update({x: int(x in ones) for x in other})
    pt = "".join(P.get(i, rng.choice(AZ)) for i in range(N))
    want = signature(CODE)
    for attempt in range(1, 100001):
        shifts = [rng.choice(SIGNS) for _ in range(9)]
        rows = []
        for j in range(9):
            available = [list(range(b, 26, 2)) for b in (0, 1)]
            for seq in available:
                rng.shuffle(seq)
            rows.append("".join(AZ[available[(tags[x] + j + 1) % 2].pop()] for x in AZ))
        code = [
            (AZ.index(rows[i % 9][AZ.index(x)]) + (i // 9) * shifts[i % 9]) % 26
            for i, x in enumerate(pt)
        ]
        if signature(code) == want:
            return {"attempt": attempt, "shifts": shifts, "rows": rows, "plain": pt, "code": code}
    raise AssertionError("count limit")


def pool(code):
    choices = []
    indexes = []
    for bit in (0, 1):
        ids = [i for i in FRONT if code[i] % 2 == bit]
        indexes.append(ids)
        choices.append(np.array(sorted(set(permutations(code[i] for i in ids))), dtype=np.int16))
    n, m = map(len, choices)
    assert n * m == 453600
    array = np.broadcast_to(np.asarray(code, dtype=np.int16), (n * m, N)).copy()
    array[:, indexes[0]] = np.repeat(choices[0], m, axis=0)
    array[:, indexes[1]] = np.tile(choices[1], (n, 1))
    return array


def subsets(a, code):
    c = np.array(code)
    delta = (a[:, RIGHT] - a[:, LEFT]) % 26
    small = np.isin(delta, np.array(SIGNS) % 26).all(axis=1)
    i, j = CROSS[0]
    agree = np.isin((c[j] - a[:, i]) % 26, (np.array(SIGNS) * ((j - i) // 9)) % 26)
    return {
        "all": np.ones(len(a), bool),
        "change_edges": (a[:, MIDDLE] == c[MIDDLE]).all(1),
        "change_middle": (a[:, BOTH] == c[BOTH]).all(1),
        "separate": (np.sort(a[:, MIDDLE], axis=1) == np.sort(c[MIDDLE])).all(1),
        "four_small": small,
        "four_same": (delta == (c[RIGHT] - c[LEFT]) % 26).all(1),
        "five_small": small & agree,
    }


def analyze(code):
    base = fit([code], B).sum(axis=1)[0]
    parts = {}
    for key, positions in REGIONS.items():
        values = fit([code], B | {i: F[i] for i in positions})[0]
        total = values.sum(0)
        parts[key] = {"ratio": (total / base).tolist(), "weight9": (values[8] / total).tolist()}
    target = np.array(parts["all"]["ratio"])
    a = pool(code)
    filters = subsets(a, code)
    scores = []
    for k in range(0, len(a), 1500):
        scores.append(fit(a[k : k + 1500], P).sum(1) / base)
    y = np.concatenate(scores)
    metrics = {}
    for key, mask in filters.items():
        d = y[mask] - target
        metrics[key] = {
            "size": len(d),
            "higher": (d > EPS).sum(0).tolist(),
            "ties": (abs(d) <= EPS).sum(0).tolist(),
            "rank": (d >= -EPS).mean(0).tolist(),
            "max": y[mask].max(0).tolist(),
        }
    dist = np.min(abs(y - target) + (abs(y - target) <= EPS), axis=0)
    print("closest", dist, "tie", metrics["all"]["ties"], flush=True)
    print([(k, m["size"], m["rank"][0]) for k, m in metrics.items()], flush=True)
    return {
        "parts": parts,
        "scores": metrics,
        "closest_other": dist.tolist(),
        "ties": [a[abs(y[:, k] - target[k]) <= EPS][:, FRONT].tolist() for k in range(3)],
    }


def main():
    sample = positive()
    result = {
        "seed": SEED,
        "plant": sample,
        "actual": analyze(CODE),
        "synthetic": analyze(sample["code"]),
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
