"""注目した刻字を開く前に、離れた53位置で学習した各送りの重みを確定する。"""

from fractions import Fraction
from itertools import combinations
from math import prod

import numpy as np

from .dataset import AZ, CORE, CT, EXTRA, FRONT, PUBLIC, N, inputs


def inspect(code, width, detail=False):
    result = []
    for j in range(width):
        positions = [i for i in CORE if i % width == j]
        values = []
        for d in range(width % 2, 26, 2):
            weight = 1
            count = [0] * 26
            pairs = 0
            for i in positions:
                cell = (code[i] - (i // width) * d) % 26
                pairs += count[cell]
                count[cell] += 1
                weight *= count[cell]
            values.append({"step": d, "weight": weight, "pairs": pairs} if detail else weight)
        result.append(values)
    return result


def planted(case):
    width = len(case["shifts"])
    code = [AZ.index(x) if i in CORE else None for i, x in enumerate(case["cipher"])]
    rows = inspect(code, width)
    return [
        {"weight": v[d // 2] / sum(v), "top": max(v) == v[d // 2] and v.count(v[d // 2]) == 1}
        for d, v in zip(case["shifts"], rows, strict=True)
    ]


def blind_record():
    code = inputs(CT, 0, 0, False)
    rows = inspect(code, 9, True)
    pairs = []
    for j, opts in enumerate(rows):
        total = sum(o["weight"] for o in opts)
        positions = [i for i in CORE if i % 9 == j]
        same = 0
        for i, k in combinations(positions, 2):
            compatible = (code[i] + i - code[k] - k) % 2 == 0
            possible = [o for o in opts if (code[k] - code[i] - (k - i) // 9 * o["step"]) % 26 == 0]
            assert len(possible) == int(compatible)
            if not possible:
                continue
            same += 1
            found = possible[0]
            pairs.append(
                {
                    "column": j + 1,
                    "sites": [i + 1, k + 1],
                    "step": found["step"],
                    "probability": found["weight"] / total,
                }
            )
        assert same == sum(o["pairs"] for o in opts)
    return {"columns": rows, "same_cells": sorted(pairs, key=lambda p: -p["probability"])}


def feasible(code, J, pins):
    sites = [i for i in pins if i % 9 == J]
    return [
        d
        for d in range(1, 26, 2)
        if all(
            ((code[b] - code[a] - (b - a) // 9 * d) % 26 == 0) == (pins[a] == pins[b])
            for a, b in combinations(sites, 2)
        )
    ]


def compare(estimate, noise):
    assert len(noise) == EXTRA
    return {
        "ratio": float(estimate),
        "fraction": str(estimate),
        "at_least": sum(v >= estimate for v in noise),
        "ties": sum(v == estimate for v in noise),
    }


def after_reveal(record):
    """公開から定まる送りの重みと、4つの等字仮説での予測刻字の重みを示す。"""
    code = list(map(AZ.index, CT))
    known = [feasible(code, j, PUBLIC) for j in range(9)]
    training = [feasible(code, j, FRONT) for j in range(9)]
    settings = {j: v[0] for j, v in enumerate(known) if len(v) == 1}
    assert len(settings) == 5
    rows = np.frombuffer(inputs(CT, 0, EXTRA, False), dtype=np.uint8).reshape(EXTRA + 1, N).tolist()
    ratios = {j: [] for j in settings}
    for r, trial in enumerate(rows):
        table = inspect(trial, 9)
        if not r:
            assert table == [[o["weight"] for o in col] for col in record["columns"]]
        for j, step in settings.items():
            ratios[j].append(Fraction(13 * table[j][step // 2], sum(table[j])))
    steps = []
    for j in range(9):
        row = {"column": j + 1, "front": training[j], "public": known[j]}
        if j in settings:
            opts = record["columns"][j]
            v = opts[settings[j] // 2]["weight"]
            a = ratios[j]
            row.update(compare(a[0], a[1:]))
            row.update(
                {
                    "rank": 1 + sum(o["weight"] > v for o in opts),
                    "same_weight": sum(o["weight"] == v for o in opts),
                }
            )
        steps.append(row)
    tests = []
    selected = []
    for source, target in [(27, 36), (67, 40), (23, 41), (69, 42)]:
        i, k = source - 1, target - 1
        j = i % 9
        assert k % 9 == j and i in PUBLIC and k not in CORE and k not in PUBLIC
        d = settings[j]
        out = [AZ[(code[i] + (k - i) // 9 * step) % 26] for step in range(1, 26, 2)]
        assert len(set(out)) == 13 and out[d // 2] == CT[k]
        selected.append(j)
        tests.append(
            {
                "site": target,
                "source": source,
                "letter": PUBLIC[i],
                "cipher": CT[k],
                "column": j + 1,
                "step": d,
                "prediction": {x: o["weight"] for x, o in zip(out, record["columns"][j], strict=True)},
            }
        )
    assert len(set(selected)) == 4
    product = {}
    for label, columns in [("four", selected), ("all", list(settings))]:
        weights = [prod(a) for a in zip(*(ratios[j] for j in columns), strict=True)]
        product[label] = compare(weights[0], weights[1:])
    return {"columns": steps, "transfers": tests, "joint": product}
