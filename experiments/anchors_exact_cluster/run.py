"""H208　位置と重複を区別した刻字の対応数を、包除原理で正確に数える。"""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb, factorial
from pathlib import Path

from experiments.anchors_clusters.run import EMPTY, patterns, sample
from experiments.anchors_influence.run import SEED as PREV
from experiments.anchors_influence.run import corpus
from experiments.anchors_prose.run import plant
from experiments.anchors_unseen.run import CODE, NAMES, np

HERE = Path(__file__).resolve().parent
SEED = 20836
DOMAIN = patterns()["progress9"]
POSITIONS = tuple(DOMAIN)
HITS = tuple(i for i in POSITIONS if CODE[i] in DOMAIN[i])
assert len(HITS) == 4 and len(POSITIONS) == 40


def convolve(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


class Block:
    def __init__(self, positions, targets, cards):
        self.sites = frozenset(positions)
        ids = sorted({y for i in positions for y in targets[i]})
        self.capacity = tuple(cards[y] for y in ids)
        self.order = [(i, [ids.index(y) for y in targets[i]]) for i in sorted(positions)]

    def rook(self, required):
        ways = {self.capacity: 1}
        for i, cells in self.order:
            following = defaultdict(int)
            for rest, count in ways.items():
                if i not in required:
                    following[rest] += count
                for j in cells:
                    if rest[j]:
                        updated = rest[:j] + (rest[j] - 1,) + rest[j + 1 :]
                        following[updated] += count * rest[j]
            ways = following
        result = [0] * (1 + len(self.order))
        for available, count in ways.items():
            result[sum(self.capacity) - sum(available)] += count
        return result


class Deck:
    def __init__(self, par):
        self.par = par
        cards = Counter(CODE[i] for i in EMPTY if CODE[i] % 2 == par)
        self.n = sum(cards.values())
        self.targets = {i: set(DOMAIN[i]) & set(cards) for i in POSITIONS if CODE[i] % 2 == par}
        unused = {i for i, row in self.targets.items() if row}
        self.blocks = []
        while unused:
            linked = {min(unused)}
            while True:
                available = set.union(*(self.targets[k] for k in linked))
                new = {k for k in unused if self.targets[k] & available}
                if new == linked:
                    break
                linked = new
            unused -= linked
            self.blocks.append(Block(linked, self.targets, cards))

    def polynomial(self, required):
        p = [1]
        for blk in self.blocks:
            p = convolve(p, blk.rook(required & blk.sites))
        return p

    def distribution(self):
        p = self.polynomial(frozenset())
        den = factorial(self.n)
        out = []
        for m in range(len(p)):
            count = sum(
                x * factorial(self.n - j) * (-1) ** (j - m) * comb(j, m)
                for j, x in enumerate(p)
                if j >= m
            )
            assert count >= 0
            out.append(Fraction(count, den))
        assert sum(out) == 1
        return out

    def only(self, chosen):
        required = frozenset(chosen) & self.targets.keys()
        if any(not self.targets[i] for i in required):
            return Fraction(0)
        p = self.polynomial(frozenset(required))
        total = sum(
            x * factorial(self.n - k) * (-1) ** (k - len(required))
            for k, x in enumerate(p)
            if k >= len(required)
        )
        assert total >= 0
        return Fraction(total, factorial(self.n))


def exact():
    a, b = Deck(0), Deck(1)
    dist = convolve(a.distribution(), b.distribution())
    nearby = consecutive = Fraction(0)
    local = []
    for group in combinations(POSITIONS, 4):
        close = group[-1] - group[0] < 7
        compressed = POSITIONS.index(group[-1]) - POSITIONS.index(group[0]) == 3
        if not (close or compressed):
            continue
        p = a.only(group) * b.only(group)
        nearby += close * p
        consecutive += compressed * p
        local.append(
            {
                "positions": [i + 1 for i in group],
                "consecutive": compressed,
                "span7": close,
                "probability": str(p),
            }
        )
    assert sum(q["consecutive"] for q in local) == 37
    rates = {
        "exactly4": dist[4],
        "consecutive": consecutive,
        "span7": nearby,
        "observed": a.only(HITS) * b.only(HITS),
        "given4": consecutive / dist[4],
        "span7_given4": nearby / dist[4],
    }
    print({name: float(p) for name, p in rates.items()}, flush=True)
    return {
        "groups": [a.n, b.n],
        "frequency": list(map(str, dist)),
        "fractions": {k: str(v) for k, v in rates.items()},
        "rates": {k: float(v) for k, v in rates.items()},
        "details": local,
    }


TARGET = np.array([[j in DOMAIN[i] for j in range(26)] for i in POSITIONS])
HERE_HITS = [POSITIONS.index(i) for i in HITS]


def count(data):
    match = TARGET[np.arange(len(POSITIONS)), data[:, POSITIONS]]
    size = match.sum(axis=1)
    rows = match[size == 4]
    idx = np.nonzero(rows)[1].reshape(-1, 4)
    span = np.array(POSITIONS)[idx[:, 3]] - np.array(POSITIONS)[idx[:, 0]]
    return np.array(
        [
            len(data),
            len(rows),
            np.sum(idx[:, 3] - idx[:, 0] == 3),
            np.sum(span < 7),
            np.sum(np.all(idx == HERE_HITS, axis=1)),
        ],
        dtype=int,
    )


def main():
    summary = exact()
    rng = np.random.default_rng(SEED)
    rates = count(np.array([CODE]))
    for k in range(0, 999999, 4000):
        batch = np.repeat(np.array([CODE], dtype=np.uint8), min(4000, 999999 - k), axis=0)
        rates += count(sample(batch, rng))
    print("actual + shuffle", rates, flush=True)
    inputs = list(corpus())
    results = {}
    for idx, label in enumerate(NAMES):
        ct = np.array(
            [plant(txt, idx, PREV + idx * 100000 + t * 3 + 1) for t, (_, _, txt) in enumerate(inputs)],
            dtype=np.uint8,
        )
        results[label] = [count(ct).tolist(), count(sample(ct, rng)).tolist()]
        print(label, results[label], flush=True)
    obj = {
        "seed": SEED,
        "exact": summary,
        "labels": ["n", "exactly4", "consecutive", "span7", "observed"],
        "actual_and_shuffled": rates.tolist(),
        "calibration": results,
    }
    (HERE / "results.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
