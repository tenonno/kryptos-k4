"""H202　公開対応と偶奇を与えたまま、未知位置の出現率で表を検査する。"""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import json
from collections import Counter
from functools import cache
from math import prod
from pathlib import Path
from random import Random

import numpy as np

from experiments.anchors_words.run import ROWS
from experiments.position36_independent.run import WEIGHTS
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 20236
CODE = list(map(AZ.index, CT))
Q = [(i + y + 1) % 2 for i, y in enumerate(CODE)]
FREQ = np.array(WEIGHTS, float) * 26 / sum(WEIGHTS)
PINS = {i: AZ.index(x) for i, x in PUBLIC.items()}
N = len(CT)
EXCLUDED = set(PINS) | {0, 1, 12, 19, 77, 82, 92, 93} | set(range(34, 46))
MAIN = sorted(set(range(N)) - EXCLUDED)
REDUCED = [i for i in MAIN if i not in range(46, 57) and i < 94]
assert (len(MAIN), len(REDUCED)) == (53, 39)
NAMES = ("small9", "all9", "fixed16")
COHORTS = tuple((ROWS == q).astype(float) for q in (0, 1))
STEPS = ((1, 3, 23, 25), tuple(range(1, 26, 2)), (0,))


@cache
def draw(q, excluded, powers):
    """残る文字集合から異なる文字を等率に選んだときの出現率のべきの積の期待値。"""
    if not powers:
        return 1.0
    a = powers[0]
    other = powers[1:]
    result = power(q, excluded, a) * draw(q, excluded, other)
    for pos, b in enumerate(other):
        common = tuple(sorted((*other[:pos], *other[pos + 1 :], a + b), reverse=True))
        result -= draw(q, excluded, common)
    result /= 13 - len(excluded) - len(other)
    assert np.all(result > 0)
    return result


@cache
def power(q, excluded, a):
    allowed = FREQ**a
    allowed[list(excluded)] = 0.0
    return COHORTS[q] @ allowed


def model_columns(w, j, steps):
    obs = [i for i in PINS if i % w == j]
    for d in steps:
        pairs = {(PINS[i], (CODE[i] - (i // w) * d) % 26) for i in obs}
        reverse = {y: x for x, y in pairs}
        if len(reverse) == len(pairs) == len(dict(pairs)):
            yield d, reverse


def plan(mode, keep):
    w = 9 if mode < 2 else 16
    cols = []
    for j in range(w):
        positions = [i for i in keep if i % w == j]
        excluded = tuple(
            tuple(sorted({x for i, x in PINS.items() if i % w == j and Q[i] == q})) for q in range(2)
        )
        choices = list(model_columns(w, j, STEPS[mode]))
        assert choices
        cols.append((positions, excluded, choices))
    return cols


def mass(keep, bits_by_position=Q):
    bits = Counter(bits_by_position[i] for i in keep)
    weights = prod((power(q, (), 1) / 13) ** bits[q] for q in (0, 1))
    assert np.all(weights > 0)
    return weights


def score(code, cols, denom, bits_by_position=Q, factors=None):
    w = len(cols)
    joint = np.ones(len(ROWS))
    alt = None
    for j, (positions, excluded, choices) in enumerate(cols):
        current = np.zeros(len(ROWS))
        for d, reverse in choices:
            counts = ({}, {})
            scale = 1.0
            for i in positions:
                y = (code[i] - (i // w) * d) % 26
                if y in reverse:
                    scale *= FREQ[reverse[y]]
                else:
                    group = counts[bits_by_position[i]]
                    group[y] = group.get(y, 0) + 1
            left, right = [
                draw(q, excluded[q], tuple(sorted(group.values(), reverse=True)))
                for q, group in enumerate(counts)
            ]
            acc = scale * left * right
            current += acc
            if w == 9 and j == 1 and d == 13:
                alt = joint * acc / len(choices)
        current /= len(choices)
        if factors is not None:
            factors.append(current)
        joint *= current
        if alt is not None and j > 1:
            alt *= current
    ratio = joint.sum() / denom
    return float(ratio), float(alt.sum() / joint.sum()) if alt is not None else None


def plant(cols, keep, weights, rng):
    split = rng.choices(ROWS, weights=weights, k=1)[0]
    sets = [list(map(int, np.where(split == q)[0])) for q in range(2)]
    pt = [PINS.get(i, rng.randrange(26)) for i in range(N)]
    for i in keep:
        letters = sets[Q[i]]
        pt[i] = rng.choices(letters, weights=[WEIGHTS[x] for x in letters])[0]
    w = len(cols)
    code = [None] * N
    for j, (_, _, choices) in enumerate(cols):
        d, reverse = rng.choice(choices)
        table = {x: y for y, x in reverse.items()}
        for q in (0, 1):
            blank = [x for x in sets[q] if x not in table]
            cells = [y for y in range(26) if (j + 1 + y) % 2 == q and y not in reverse]
            rng.shuffle(cells)
            table.update(zip(blank, cells, strict=True))
        for i in range(j, N, w):
            code[i] = (table[pt[i]] + d * (i // w)) % 26
        # 出力表自体の文字を順に進める別手順で照合。
        wheel = "".join(AZ[table[x]] for x in range(26))
        for i in range(j, N, w):
            assert AZ[code[i]] == wheel[pt[i]]
            wheel = "".join(AZ[(AZ.index(x) + d) % 26] for x in wheel)
    assert all(code[i] == CODE[i] for i in PUBLIC)
    assert all((code[i] - CODE[i]) % 2 == 0 for i in keep)
    return code


def test(keep, rng):
    plans = [plan(m, keep) for m in range(3)]
    allowed = [[i for i in keep if CODE[i] % 2 == bit] for bit in range(2)]
    weights = mass(keep)
    denom = weights.sum()

    def shuffle(code):
        tmp = code.copy()
        for positions in allowed:
            for i, k in zip(positions, rng.sample(positions, len(positions)), strict=True):
                tmp[i] = code[k]
        return tmp

    def run(code):
        results = [score(code, cols, denom) for cols in plans]
        return [a for a, b in results] + [results[1][1]]

    actual = run(CODE)
    print(len(keep), actual, flush=True)
    null = [run(shuffle(CODE)) for _ in range(999)]
    rank = [
        (1 + sum(x >= v - 1e-12 for x in ys)) / 1000
        for ys, v in zip(zip(*null, strict=True), actual, strict=True)
    ]
    print("upper", rank, "median", np.median(null, axis=0), flush=True)
    controls = {}
    for k, cols in enumerate(plans):
        rows = []
        for _ in range(64):
            code = plant(cols, keep, weights, rng)
            rows.append([run(code), run(shuffle(code))])
        controls[NAMES[k]] = rows
        print(NAMES[k], sum(a[k] > b[k] + 1e-12 for a, b in rows), flush=True)
    return {
        "keep": [i + 1 for i in keep],
        "actual": actual,
        "upper": rank,
        "null": null,
        "controls": controls,
    }


def main():
    rng = Random(SEED)
    results = {
        "seed": SEED,
        "metrics": [*NAMES, "d2=13"],
        "weights": WEIGHTS,
        "main": test(MAIN, rng),
        "reduced": test(REDUCED, rng),
    }
    print(draw.cache_info(), flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
