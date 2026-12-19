"""H208　刻字を一枚ずつ処理し、次の刻字ではもう満たせない位置を消す計算。"""

import json
from collections import defaultdict
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

from experiments.anchors_clusters.verify import CODE, FREE, conditions

HERE = Path(__file__).resolve().parent


def matchings(positions, sets, par, mandatory):
    cards = sorted(CODE[i] for i in FREE if CODE[i] % 2 == par)
    forced = sum(1 << j for j, i in enumerate(positions) if i in mandatory and CODE[i] % 2 == par)
    alive = [
        sum(1 << j for j, i in enumerate(positions) if CODE[i] % 2 == par and y in sets[j])
        for y in cards
    ]
    available = [0] * (len(cards) + 1)
    for i in range(len(cards) - 1, -1, -1):
        available[i] = available[i + 1] | alive[i]
    if forced & ~available[0]:
        return 0, {}, len(cards)
    table = {(0, 0): 1}
    for j, mask in enumerate(alive):
        next_table = defaultdict(int)
        aft = available[j + 1]
        needed = forced & available[j] & ~aft
        for (done, k), n in table.items():
            if not needed & ~done:
                next_table[done & aft, k] += n
            options = mask & ~done
            while options:
                choice = options & -options
                options ^= choice
                now = done | choice
                if not needed & ~now:
                    next_table[now & aft, k + 1] += n
        table = next_table
    assert all(not tag for tag, n in table)
    return (
        forced.bit_count(),
        {k: n * factorial(len(cards) - k) for (_, k), n in table.items()},
        len(cards),
    )


def prob(positions, sets, mandatory):
    p = Fraction(1)
    for bit in (0, 1):
        used, terms, n = matchings(positions, sets, bit, mandatory)
        p *= Fraction(sum((-1) ** (k - used) * v for k, v in terms.items()), factorial(n))
    return p


def main():
    obj = json.loads((HERE / "results.json").read_text())["exact"]
    _, pos, sets, letters = next(row for row in conditions() if row[0] == "progress9")
    den = [Fraction(1)]
    for b in (0, 1):
        _, terms, n = matchings(pos, sets, b, set())
        stage = defaultdict(Fraction)
        for k, v in terms.items():
            for m in range(k + 1):
                for i, r in enumerate(den):
                    stage[m + i] += r * Fraction(v * (-1) ** (k - m) * comb(k, m), factorial(n))
        den = [stage[i] for i in range(max(stage) + 1)]
    assert den + [Fraction(0)] * (len(obj["frequency"]) - len(den)) == list(
        map(Fraction, obj["frequency"])
    )
    assert sum(den) == 1
    exact = prob(pos, sets, {int(i) - 1 for i in letters})
    assert str(exact) == obj["fractions"]["observed"]
    for row in obj["details"]:
        required = {i - 1 for i in row["positions"]}
        assert str(prob(pos, sets, required)) == row["probability"]
    for k in ("consecutive", "span7"):
        p = sum(Fraction(r["probability"]) for r in obj["details"] if r[k])
        assert str(p) == obj["fractions"][k]
    print(len(den), len(obj["details"]), float(den[4]), float(exact))


if __name__ == "__main__":
    main()
