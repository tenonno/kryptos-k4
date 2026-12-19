"""H269　英語だけの確率を前向きに足し、一様英字は表の補完を直接計数する。"""

import gzip
import json
from collections import defaultdict
from itertools import product
from math import perm

import numpy as np

from experiments.width_four_joint.run import (
    AZ,
    HERE,
    PUBLIC,
    SEED,
    SOURCES,
    N,
    U,
    baseline,
    calc,
    material,
    questions,
)
from experiments.width_four_joint.summarize import summary
from experiments.width_free_pairs.verify import reencrypt
from experiments.width_markov.constraints import CT, groups
from experiments.width_parity_pairs.verify import check_keys


def forward(lm, mode, pins):
    if mode == "parity":
        q, parts = groups(CT)
        multiplier = 2
    else:
        q, parts = [0] * N, np.zeros((1, 26), int)
        multiplier = 1

    def total(pins):
        v = None
        for j in U:
            if v is None:
                v = lm[-1, :]
            elif j - 1 not in U:
                v = v.sum(1)[:, None] * lm[-1, :]
            else:
                v = v @ lm[:26, :]
            v = v * (parts == q[j]) * multiplier
            if j in pins:
                v *= np.arange(26) == AZ.index(pins[j])
        return v.sum()

    return total(pins) / total({})


def exact(mode, s, pins):
    if mode == "parity":
        q, parts = groups(CT)
        assert all((parts[:, AZ.index(x)] == q[i]).all() for i, x in pins.items())
        bits = parts[0]
        m = 13
    else:
        q, bits = [0] * N, [0] * 26
        m = 26
    a = {**PUBLIC, **pins}
    fixed = defaultdict(dict)
    cells = defaultdict(set)
    for j in range(s, N - 1, 2):
        pair = CT[j : j + 2]
        cells[q[j], q[j + 1]].add(pair)
        for k in (0, 1):
            if j + k in a:
                assert fixed[pair].setdefault(k, a[j + k]) == a[j + k]
    ways = m
    denom = 1
    for (left, right), terms in cells.items():
        slots = [
            x + y
            for x, y in product(AZ, repeat=2)
            if bits[AZ.index(x)] == left and bits[AZ.index(y)] == right
        ]
        required = [
            [z for z in slots if all(z[b] == x for b, x in fixed[pair].items())]
            for pair in terms
            if pair in fixed
        ]
        hits = sum(len(set(p)) == len(p) for p in product(*required))
        ways *= hits * perm(len(slots) - len(required), len(terms) - len(required))
        denom *= perm(len(slots), len(terms))
    return ways * m**96 / (denom * m ** len(U))


def cross():
    checks = {}
    lm, _ = material()
    for mode in SOURCES:
        error = 0.0
        for word in ("ANST", "ANDT"):
            pins = dict(enumerate(word, 40))
            for p in [pins, {i: x for i, x in pins.items() if i > 41}]:
                actual = baseline(CT, lm, mode, p)
                error = max(error, abs(actual / forward(lm, mode, p) - 1))
        assert error < 1e-10
        flat = []
        for s in (0, 1):
            pins = dict(enumerate("ANST", 40))
            perfect = exact(mode, s, pins)
            v = calc(CT, np.full((27, 26), 1 / 26), mode, s, pins, SEED + s, 65536)
            assert abs(v["value"] - perfect) < 6 * v["se"] + 1e-11
            flat.append([perfect, v["value"], v["se"]])
        checks[mode] = {"direct": flat, "english_max_relative": error}
    return checks


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    assert json.loads((HERE / "results.json").read_text()) == summary(rows)
    for mode, folder in SOURCES.items():
        with gzip.open(folder / "samples.json.gz", "rt") as f:
            samples = json.load(f)["secrets"]
        (check_keys if mode == "parity" else reencrypt)(samples)
    undefined = 0
    for r, (mode, old, word) in zip(rows, questions(), strict=True):
        assert (r["mode"], r["kind"], r["index"], r["word"]) == (mode, old["kind"], old["index"], word)
        for current, src in zip(r["cases"], old["cases"], strict=True):
            assert current.get("den") == src.get("ratio")
            if "p" in current:
                assert abs(current["p"] * current["den"] - current["value"]) < 1e-9 * max(
                    1, current["value"]
                )
            else:
                undefined += 1
    out = {"records": len(rows), "undefined_sides": undefined, "encrypted": 96, "cross": cross()}
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
