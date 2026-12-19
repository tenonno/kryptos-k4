"""H217　先に37〜39を表の追加条件に入れ、比例定数を含めて再集計する。"""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from experiments.anchors_unseen.run import MAIN
from experiments.anchors_unseen.verify import (
    ALTS,
    AZ,
    BELONG,
    CT,
    PUBLIC,
    P,
    Q,
    average,
    np,
)

HERE = Path(__file__).resolve().parent


@lru_cache(None)
def value(style, j, target, extended):
    original = [p for p in PUBLIC if p % 9 == j]
    eligible = 0
    weights = np.zeros(len(ALTS))
    for d in range(-11, 14, 2) if style == "full" else (-3, -1, 1, 3):
        cell = {i: (AZ.index(CT[i]) - (i // 9) * d) % 26 for i in range(j, len(CT), 9)}
        row = {cell[i]: PUBLIC[i] for i in original}
        if any(row[cell[i]] != PUBLIC[i] for i in original) or len(set(row.values())) != len(row):
            continue
        eligible += 1
        required = {PUBLIC[i]: Q[i] for i in original}
        prob = 1.0
        if target:
            pos = 36 + j
            if cell[pos] in row:
                if row[cell[pos]] != target:
                    continue
            elif target in required:
                continue
            else:
                prob /= 13 - sum(t == Q[pos] for t in required.values())
                row[cell[pos]] = target
            required[target] = Q[pos]
        hits = Counter(cell[i] for i in MAIN if i % 9 == j) if extended else Counter()
        for y, x in row.items():
            prob *= P[x] ** hits.pop(y, 0)
        vec = np.full(len(ALTS), prob)
        for bit in (0, 1):
            forbidden = tuple(sorted(x for x, b in required.items() if b == bit))
            freq = tuple(sorted(n for y, n in hits.items() if (y + j + 1) % 2 == bit))
            vec *= average(bit, forbidden, freq)
        weights += vec
    if target:
        weights *= BELONG[target] == Q[36 + j]
    return weights / eligible


def likelihood(style, more, keys):
    return np.prod([value(style, j, keys.get(j), more) for j in range(9)], axis=0).sum()


def main():
    doc = json.loads((HERE / "results.json").read_text())
    errors = []
    for style, trial in doc["modes"].items():
        for stage in ("base", "actual"):
            more = stage == "actual"
            den = likelihood(style, more, {})
            for j, by_letter in enumerate(trial[stage]["marginal"]):
                for x, p in by_letter.items():
                    errors.append(abs(likelihood(style, more, {j: x}) / den - p))
            for word, n in trial[stage]["probability"].items():
                errors.append(abs(likelihood(style, more, dict(enumerate(word))) / den - n))
        p = trial["actual"]["probability"]["URP"]
        count = min(
            sum(x <= p + 1e-14 for x in trial["null"]), sum(x >= p - 1e-14 for x in trial["null"])
        )
        assert trial["two_sided"] == min(1, 2 * (1 + count) / 1000)
        print(
            style,
            sum(b > a + 1e-14 for a, b, _ in trial["controls"]),
            sum(b > c + 1e-14 for a, b, c in trial["controls"]),
        )
    print(len(errors), max(errors))
    assert max(errors) < 1e-12


if __name__ == "__main__":
    main()
