"""H261　公開語の片方だけを使用する予測と、予測後に開く全位置の採点。"""

import itertools
from functools import lru_cache
from math import exp
from pathlib import Path

import numpy as np

from experiments.crib_parity_english.run import partitions
from experiments.width_parity_pairs.model import (
    AZ,
    FULL,
    Joint,
    N,
    Sample,
    normalize,
    symbols,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS

HERE = Path(__file__).resolve().parent
SEED = 26166
CAP = 1024
DRAWS = 8192
REFINE = 65536
CUTS = sorted({0, N, *CRIBS.keys(), *(i + len(s) for i, s in CRIBS.items())})
SPANS = [tuple(range(i, j)) for i, j in itertools.pairwise(CUTS)]
LEFT, RIGHT = [tuple(range(i, i + len(word))) for i, word in sorted(CRIBS.items())]
SPLITS = {"front": (LEFT, RIGHT), "rear": (RIGHT, LEFT)}
CENTRAL = tuple(range(40, 44))


def bitstring(code):
    return [(i + 1 + AZ.index(x)) % 2 for i, x in enumerate(code)]


@lru_cache(10)
def possibilities(labels):
    return partitions(dict(labels))


def model_for(code, lm, known, limit, seed):
    q = bitstring(code)
    labels = {x: q[i] for i, x in known.items()}
    assert all(labels[x] == q[i] for i, x in known.items())
    allparts = possibilities(tuple(sorted(labels.items())))
    n = len(allparts)
    parts = (
        allparts
        if limit is None or n <= limit
        else allparts[np.random.default_rng(seed).choice(n, limit, replace=False)]
    )
    blocks = [s for s in SPANS if s[0] not in known]
    eng = Joint(code, lm, blocks=blocks, split=(q, parts))
    assert set(eng.active) == set(range(N)) - set(known)
    return eng, n


def draw_case(code, eng, base, known, target, s, seed, n):
    spec = symbols(code, s, known_letters=known)
    if spec is None:
        return {"status": "impossible", "ratio": 0.0}
    labels, _, counts, _, allowed = spec
    d = eng.compute(labels, allowed)
    if not d["done"]:
        return {"status": "width"}
    process = Sample(eng, spec, targets=[i + 1 for i in target])
    scale = exp(normalize(counts, base, d["score"], process.n, len(eng.active)))
    m, ss, h, error = process.estimate(d["per_part"], np.random.default_rng(seed), n)
    if not m:
        return {"status": "empty"}
    return {
        "status": "ok",
        "ratio": scale * m,
        "ess": n * m**2 / ss,
        "check": error,
        "se_ratio": scale * (max(0.0, ss - m * m) / (n - 1)) ** 0.5,
        "p": {str(i + 1): (v / m).tolist() for i, v in zip(target, h, strict=True)},
    }


def fit(code, lm, known, target, seed, part_seed, cap=CAP, n=DRAWS):
    eng, count = model_for(code, lm, known, cap, part_seed)
    d = eng.compute(FULL, [AZ] * N, want=target)
    base = d["score"]
    both = [draw_case(code, eng, base, known, target, s, seed + s, n) for s in (0, 1)]
    r = {
        "parts": count,
        "used": len(eng.parts),
        "base": base,
        "q": {str(i + 1): p.tolist() for i, p in d["marg"].items()},
        "sides": both,
    }
    eng.domain.cache_clear()
    return r


def choose(predicted):
    first, second = predicted["sides"]
    if "ratio" not in first or "ratio" not in second:
        return None
    x, y = first["ratio"], second["ratio"]
    if x + y <= 0:
        return None
    if x == y:
        return 2
    return int(y > x)


def train(code, lm, train_indices, hold_indices, seed, part_seed, cap=CAP, n=DRAWS):
    # 保留する語は位置だけを受け取る。既知の文字を読み出すのも訓練位置のみ。
    known = {i: PUBLIC[i] for i in train_indices}
    values = fit(code, lm, known, hold_indices + CENTRAL, seed, part_seed, cap, n)
    values["selected"] = choose(values)
    return values


def score(training, both, held):
    choice = training["selected"]
    baseline = 2 ** len(held) * both["parts"] / training["parts"] * both["base"] / training["base"]
    stats = {"parity": baseline}
    if choice is None or not all("ratio" in v for v in both["sides"]):
        return stats | {"status": "unknown"}
    x, y = [v["ratio"] for v in training["sides"]]
    a, b = [v["ratio"] for v in both["sides"]]
    ratios = [a / x if x else None, b / y if y else None, (a + b) / (x + y)]
    assert not (x == 0 and a > 0 or y == 0 and b > 0)
    stats.update(status="ok", scores=ratios, chosen=ratios[choice], joint=baseline * ratios[choice])

    def assess(tag):
        good = top = 0
        for i in held:
            j = str(i + 1)
            if tag == "parity":
                p = np.array(training["q"][j])
            elif tag == 2:
                p = sum(
                    z["ratio"] * np.array(z["p"][j]) for z in training["sides"] if z["status"] == "ok"
                ) / (x + y)
            else:
                p = np.array(training["sides"][tag]["p"][j])
            hit = AZ.index(PUBLIC[i])
            good += int(p.argmax() == hit)
            top += int(hit in np.argsort(-p)[:3])
        return [good, top]

    stats["held_hits"] = {"parity": assess("parity"), "chosen": assess(choice), "mix": assess(2)}
    return stats


def open_all(code, lm, seed, part_seed, cap=CAP, n=DRAWS):
    return fit(code, lm, PUBLIC, CENTRAL, seed + 2, part_seed + 1, cap, n)


def evaluate(code, lm, direction, seed, part_seed, cap=CAP, n=DRAWS):
    a, b = SPLITS[direction]
    training = train(code, lm, a, b, seed, part_seed, cap, n)
    complete = open_all(code, lm, seed, part_seed, cap, n)
    return {"train": training, "complete": complete, "score": score(training, complete, b)}


if __name__ == "__main__":
    from time import perf_counter

    from experiments.width_markov.constraints import CT, material

    m, _ = material()
    for direction in SPLITS:
        t = perf_counter()
        x = evaluate(CT, m, direction, SEED, SEED + 8)
        print(
            direction,
            x["train"]["parts"],
            [a["ratio"] for a in x["train"]["sides"]],
            x["score"],
            round(perf_counter() - t, 2),
            flush=True,
        )
