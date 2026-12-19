"""H197　観測済みの表を列単位で直接作り、全幅を照合する。"""

import json
from collections import defaultdict
from math import comb, isclose
from pathlib import Path

from k4.data import CRIB_CHARS as P
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
F = {i: x for i, x in P.items() if i < 34}
Q = [(i + AZ.index(y)) % 2 for i, y in enumerate(CT, 1)]
STEPS = [(a, k) for a in (1, 3, 5, 7, 9, 11) for k in range(1, 8)]


def compare(given):
    groups = {x: Q[i] for i, x in given.items()}
    count = comb(26 - len(groups), 13 - sum(groups.values()))
    matrix = []
    for w in range(1, 49):
        row = [1.0] * 42
        cols = defaultdict(list)
        for i in given:
            cols[i % w].append(i)
        for indices in cols.values():
            if len(indices) < 2:
                continue
            score = {}
            for d in range(-13, 13):
                if (w + d) % 2:
                    continue
                lookup = {}
                prob = 1.0
                for i in indices:
                    x = given[i]
                    y = (AZ.index(CT[i]) - d * (i // w)) % 26
                    if x in lookup:
                        if lookup[x] != y:
                            prob = 0
                            break
                        prob *= 13
                    elif y in lookup.values():
                        prob = 0
                        break
                    else:
                        prob *= 13 / (13 - sum(k % 2 == y % 2 for k in lookup.values()))
                        lookup[x] = y
                score[d % 26] = prob
            for n, (a, k) in enumerate(STEPS):
                allowed = {d * a % 26 for d in range(-13, 14) if abs(d) < 2 * k and (w - d) % 2 == 0}
                row[n] *= sum(score[t] for t in allowed) / len(allowed)
        matrix.append(row)
    return matrix, count


def combine(matrix):
    total = list(map(sum, zip(*matrix, strict=True)))
    return [sum(total[:7]), sum(total)]


def main():
    actual = json.loads((HERE / "results.json").read_text())["actual"]
    old = json.loads((HERE.parent / "anchors_weights/results.json").read_text())["actual"]
    front, _ = compare(F)
    whole, n = compare(P)
    errors = []
    for label, rows in [("front", front), ("all", whole)]:
        expected = actual["per_width_" + label]
        for a, b in zip(rows, expected, strict=True):
            errors.extend(abs(x - y) / max(1, abs(x)) for x, y in zip(a, b, strict=True))
    for i, j in [(1, 1), (6, 0)]:
        assert isclose(actual["by_k"][i], old["holdout"][j])
    base = combine(whole)
    for key, r in actual["probs"].items():
        i, x = int(key[:-1]) - 1, key[-1]
        matrix, m = compare(P | {i: x})
        for j, t in enumerate(combine(matrix)):
            errors.append(abs(t / base[j] * m / (13 * n) - r["averages"][j]))
    for pos, profile in actual["leave_one"].items():
        rows, _ = compare({k: v for k, v in P.items() if k != int(pos) - 1})
        for j, t in enumerate(combine(rows)):
            errors.append(abs(base[j] / t - profile["gain"][j]))
    print(len(errors), max(errors))
    assert max(errors) < 1e-12


if __name__ == "__main__":
    main()
