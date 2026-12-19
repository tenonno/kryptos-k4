"""H206　列を一つ抜いたときの変化を全分割に対して求める。"""

import json
from functools import cache
from hashlib import sha256
from pathlib import Path
from random import Random

from experiments.anchors_prose.run import PLANS, plant, samples
from experiments.anchors_unseen.run import (
    CODE,
    MAIN,
    NAMES,
    PINS,
    N,
    Q,
    np,
    plan,
    power,
    score,
)
from experiments.anchors_words.run import read_books
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 20636
SAMPLES = 896
BOOKS = 8


def corpus():
    reserved = {(book, k) for book, k, _ in samples()}
    rng = Random(SEED)
    for book, terms in read_books().items():
        code = "".join(terms)
        allstarts = [i for i in range(0, len(code) - N + 1, N) if (str(book), i) not in reserved]
        for i in sorted(rng.sample(allstarts, SAMPLES)):
            yield str(book), i, code[i : i + N]


@cache
def mass(n, ones):
    return ((power(0, (), 1) / 13) ** (n - ones) * (power(1, (), 1) / 13) ** ones).sum()


def evaluate(ct):
    q = [(i + 1 + y) % 2 for i, y in enumerate(ct)]
    n = len(MAIN)
    total = sum(q[i] for i in MAIN)
    result = []
    for cols in PLANS[0]:
        factors = []
        value, _ = score(ct, cols, mass(n, total), q, factors)
        joint = np.prod(factors, axis=0)
        ratios = []
        for (positions, _, _), vector in zip(cols, factors, strict=True):
            rem = mass(n - len(positions), total - sum(q[i] for i in positions))
            without = (joint / vector).sum() / rem
            ratios.append(float(value / without))
        result.append([value, *ratios])
    return result


def shuffle(ct, rng):
    out = ct.copy()
    for b in (0, 1):
        pos = [i for i in MAIN if ct[i] % 2 == b]
        for i, j in zip(pos, rng.sample(pos, len(pos)), strict=True):
            out[i] = ct[j]
    return out


def breakdown(k, scores):
    cols = PLANS[0][k]
    w = len(cols)
    effects = []
    letters = {}
    for pos in MAIN:
        keep = [i for i in MAIN if i != pos]
        ratio, _ = score(CODE, plan(k, keep), mass(len(keep), sum(Q[i] for i in keep)))
        letters[pos + 1] = scores[0] / ratio
    for j, (positions, _, options) in enumerate(cols):
        entries = []
        for d, reverse in options:
            cells = {}
            hits = {}
            for i in positions:
                y = (CODE[i] - (i // w) * d) % 26
                cells.setdefault(y, []).append(i + 1)
                if y in reverse:
                    hits[i + 1] = AZ[reverse[y]]
            entries.append(
                {
                    "step": (d if d <= 13 else d - 26),
                    "known": hits,
                    "copies": [t for t in cells.values() if len(t) > 1],
                }
            )
        effects.append(
            {
                "column": j + 1,
                "positions": [i + 1 for i in positions],
                "ratio": scores[j + 1],
                "original_cells": {i + 1: AZ[x] for i, x in PINS.items() if i % w == j},
                "stages": entries,
            }
        )
    return {"overall": scores[0], "columns": effects, "positions": letters}


def summarize(array, actual):
    target = np.array(actual)
    eps = 1e-12

    def agg(rows):
        overall = rows[:, 0]
        worst = rows[:, 1:].min(axis=1)
        lo = overall / worst
        return {
            "n": len(rows),
            "lower": np.sum(rows <= target + eps, axis=0).tolist(),
            "min_lower": int(np.sum(worst <= min(target[1:]) + eps)),
            "omit_lower": int(np.sum(lo <= target[0] / min(target[1:]) + eps)),
            "median": np.median(rows, axis=0).tolist(),
            "min_median": float(np.median(worst)),
            "omit_median": float(np.median(lo)),
            "by_book": [int(np.sum(g <= target[0] + eps)) for g in np.split(overall, BOOKS)],
        }

    return {
        "positive": agg(array[:, 0]),
        "negative": agg(array[:, 1]),
        "wins": int(np.sum(array[:, 0, 0] > array[:, 1, 0] + eps)),
    }


def main():
    sources = list(corpus())
    assert len(sources) == BOOKS * SAMPLES
    books = [b for b, _, _ in sources[::SAMPLES]]
    actual = evaluate(CODE)
    details = {label: breakdown(k, actual[k]) for k, label in enumerate(NAMES)}
    for name, r in details.items():
        print(
            name,
            [(t["column"], round(t["ratio"], 3)) for t in r["columns"]],
            sorted(r["positions"].items(), key=lambda t: t[1])[:5],
            flush=True,
        )
    shuffle_sample = evaluate(shuffle(CODE, Random(SEED)))
    trials = {}
    for k, label in enumerate(NAMES):
        rows = [[] for _ in NAMES]
        hash_ct = sha256()
        for t, (_, _, src) in enumerate(sources):
            seed = SEED + 100000 * k + t * 3 + 1
            ct = plant(src, k, seed)
            neg = shuffle(ct, Random(seed + 1))
            hash_ct.update(bytes(ct + neg))
            for store, values in zip(rows, zip(evaluate(ct), evaluate(neg), strict=True), strict=True):
                store.append(values)
        tests = {name: summarize(np.asarray(rows[j]), actual[j]) for j, name in enumerate(NAMES)}
        trials[label] = {"results": tests, "sha256": hash_ct.hexdigest()}
        print(label, tests[label]["positive"], flush=True)
    obj = {
        "seed": SEED,
        "sources": books,
        "actual": details,
        "actual_shuffle": shuffle_sample,
        "experiments": trials,
    }
    (HERE / "results.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
