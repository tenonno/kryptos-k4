"""H249　幅4を超えた場合、1変数の全選択肢を外で平均する。"""

import gzip
import json
from random import Random

import numpy as np

from experiments.width_joint.engine import Joint, arrange, exchange, schedule, variables
from experiments.width_joint.run import (
    CT,
    HERE,
    SEED,
    SOURCE,
    STYLES,
    material,
    save,
    summary,
)


def resolve(eng, labels, allowed, order, alternate=False):
    nodes, alpha = arrange(labels, allowed, order)
    choices = []
    for i, a in alpha.items():
        if len(a) == 1:
            continue
        n = eng.domain(eng.q[i], a).shape[1]
        width = schedule(nodes, {**alpha, i: "!"}, alternate)[1]
        choices.append((width, n, i))
    w, n, pivot = min(choices)
    if w > 4:
        return {}
    support = eng.domain(eng.q[pivot], alpha[pivot])
    fixed = allowed.copy()
    for i, v in nodes.items():
        if v == pivot:
            fixed[order[i]] = "!"
    original = eng.domain
    vals = []
    try:
        for k in range(n):
            eng.domain = lambda b, a, k=k: support[:, k : k + 1] if a == "!" else original(b, a)
            d = eng.compute(labels, fixed, order, alternate=alternate)
            assert d["done"]
            vals.append(d["score"])
    finally:
        eng.domain = original
    return {"pivot": pivot + 1, "reduced_width": w, "options": n, "score": float(np.mean(vals))}


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        items = json.load(f)
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    model, _ = material()
    for k, row in enumerate(items):
        code = CT if k < len(STYLES) else bank[k - len(STYLES)]["cipher"]
        for z, case in enumerate(row["shuffle"]):
            if "score" in case:
                continue
            eng = Joint(code, model)
            labels, allowed = variables(code, row["style"])
            order = exchange(eng.q, Random(SEED + k * 1000 + z))
            case.update(resolve(eng, labels, allowed, order))
            print(k, z, case, flush=True)
            eng.domain.cache_clear()
    save(HERE / "samples.json.gz", items)
    (HERE / "results.json").write_text(json.dumps(summary(items), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
