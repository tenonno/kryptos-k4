"""H212　採点位置を固定するか、各試料で一致を選び直すかを比較する。"""

import json
from functools import lru_cache
from pathlib import Path
from random import Random

from experiments.anchors_clusters.run import EMPTY, patterns
from experiments.anchors_influence.run import mass
from experiments.anchors_prose.run import SEED as ORIGIN
from experiments.anchors_prose.run import plant, samples
from experiments.anchors_unseen.run import CODE, MAIN, NAMES, np, plan, score

HERE = Path(__file__).resolve().parent
SEED = 21236
M = patterns()
MODELS = (M["progress9"], M["progress9"], M["fixed16"])
KEEP = frozenset(MAIN)
FULL = frozenset(EMPTY)
TESTS = ("all", "main", "main_plus_own", "all_except_own", "main_plus_fixed")


def hits(code, style):
    return frozenset(i for i, d in MODELS[style].items() if code[i] in d)


@lru_cache(1024)
def choices(k, indices):
    return plan(k, indices)


def evaluate(code):
    bits = [(y + i + 1) % 2 for i, y in enumerate(code)]
    rows = []
    for k in range(3):
        own = hits(code, k)
        values = {}
        row = []
        for cells in (FULL, KEEP, KEEP | own, FULL - own, KEEP | hits(CODE, k)):
            if cells not in values:
                denom = mass(len(cells), sum(bits[i] for i in cells))
                cols = choices(k, tuple(sorted(cells)))
                values[cells] = score(code, cols, denom, bits)[0]
            row.append([values[cells], len(cells)])
        rows.append(row)
    return rows


def shuffle(code, rng):
    out = code.copy()
    for b in (0, 1):
        pos = [i for i in EMPTY if code[i] % 2 == b]
        for i, j in zip(pos, rng.sample(pos, len(pos)), strict=True):
            out[i] = code[j]
    return out


def summarize(rows, base):
    matrix = np.array(rows)
    scores = matrix[:, :, :, 0]
    counts = matrix[:, :, :, 1]
    return {
        "n": len(rows),
        "below": np.sum(scores <= base[:, :, 0] + 1e-12, axis=0).tolist(),
        "above": np.sum(scores >= base[:, :, 0] - 1e-12, axis=0).tolist(),
        "median": np.median(scores, axis=0).tolist(),
        "length": counts.mean(axis=0).tolist(),
        "smallest": counts.min(axis=0).tolist(),
        "largest": counts.max(axis=0).tolist(),
    }


def main():
    actual = evaluate(CODE)
    print(actual, flush=True)
    rng = Random(SEED)
    norm = np.array(actual)
    null = summarize([evaluate(shuffle(CODE, rng)) for _ in range(1000)], norm)
    print("null", null["above"], flush=True)
    trials = {}
    books = list(samples())[:1024]
    for k, label in enumerate(NAMES):
        positive = []
        negative = []
        for t, (_, _, text) in enumerate(books):
            ct = plant(text, k, ORIGIN + 100000 * k + t * 3 + 1)
            positive.append(evaluate(ct))
            negative.append(evaluate(shuffle(ct, rng)))
        results = summarize(positive, norm)
        comparison = summarize(negative, norm)
        trials[label] = {"natural": results, "negative": comparison}
        print(label, results["below"][k], results["median"][k], flush=True)
    r = {
        "seed": SEED,
        "modes": NAMES,
        "criteria": TESTS,
        "actual": actual,
        "null": null,
        "trials": trials,
    }
    (HERE / "results.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
