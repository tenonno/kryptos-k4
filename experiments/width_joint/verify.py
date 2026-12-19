"""H249　別順序、既存の連鎖、一様分布および全列挙による検算。"""

import gzip
import json
from itertools import product
from random import Random

import numpy as np

from experiments.width_joint.engine import FULL, Joint, exchange, variables
from experiments.width_joint.run import HERE, SEED, SOURCE, summary
from experiments.width_linked_digraph.model import Problem
from experiments.width_markov.constraints import AZ, CT, PUBLIC, STYLES, N, U, material
from experiments.width_markov.verify import synthetic, verify_masks


def brute(model):
    # 各偶奇から1文字ずつ固定に使い、残り8変数は2文字ずつ。3区間をまたぐ256通り。
    q = Joint(CT, model)
    rng = Random(SEED)
    tested = 0
    for j in [0, 123, 806, 1715]:
        tag = q.parts[j]
        pool = ["".join(x for x, b in zip(AZ, tag, strict=True) if b == k) for k in (0, 1)]
        for _ in range(3):
            selected = [rng.sample(list(row), 9) for row in pool]
            masks = [None] * N
            labels = FULL.copy()
            for i in U:
                b = q.q[i]
                n = rng.randrange(5)
                labels[i] = N + 5 * b + n
                masks[i] = "".join(selected[b][2 * n : 2 * n + 2])
            c = Joint(CT, model)
            c.parts = c.parts[j : j + 1]
            c.domain.cache_clear()
            val = c.compute(labels, masks, want=U)
            if not val["done"]:
                # 配置が広くなりすぎたら、検算用の文字数を減らす。
                for i in U:
                    if labels[i] in (N + 3, N + 7, N + 8):
                        masks[i] = masks[i][0]
                val = c.compute(labels, masks, want=U)
            assert val["done"]
            letters = {labels[i]: masks[i] for i in U}
            weights = np.zeros((N, 26))
            total = 0
            size = 0
            for xs in product(*letters.values()):
                table = dict(zip(letters, xs, strict=True))
                pt = {i: AZ.index(table[labels[i]]) for i in U}
                w = 1
                for i, x in pt.items():
                    w *= 26 * model[pt.get(i - 1, -1), x]
                total += w
                size += 1
                for i, x in pt.items():
                    weights[i, x] += w
            assert abs(val["score"] / (total / size) - 1) < 1e-9
            assert max(np.abs(val["marg"][i] - weights[i] / total).max() for i in U) < 1e-9
            tested += size
            c.domain.cache_clear()
    return tested


def main():
    model, _ = material()
    data = json.loads((HERE / "results.json").read_text())
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        records = json.load(f)
    assert summary(records) == data
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    old = json.loads((SOURCE / "results.json").read_text())["actual"]
    for x in bank:
        synthetic(x)
    error = []
    for k, style in enumerate(STYLES):
        row = data[style]
        labels, allow = variables(CT, style)
        verify_masks(style, {str(i + 1): allow[i] for i in U})
        w, _ = STYLES[style]
        state = Problem(CT, w, True, True, style.rstrip("0123456789"), PUBLIC).prepare()
        assert all(
            (labels[i] == labels[j]) == (state.roots[i] == state.roots[j])
            for i in U
            for j in U
            if len(allow[i]) > 1 and len(allow[j]) > 1
        )
        obs = Joint(CT, model)
        d = obs.compute(labels, allow, want=U, alternate=True)
        simple = obs.compute(FULL, allow, want=U, alternate=True)
        error.extend(
            [
                abs(d["score"] / row["score"] - 1),
                abs(simple["score"] / row["reference"] / old[style]["ratio"] - 1),
            ]
        )
        for i in U:
            error.extend(
                abs(p - ref["marginal"][str(i + 1)][x])
                for res, ref in ((simple, old[style]), (d, row))
                for x, p in zip(AZ, res["marg"][i], strict=True)
            )
        for z in (0, len(records[k]["shuffle"]) - 1):
            order = exchange(obs.q, Random(SEED + k * 1000 + z))
            u = obs.compute(labels, allow, order, alternate=True, naive=True)
            if u["done"]:
                error.append(abs(u["score"] / records[k]["shuffle"][z]["score"] - 1))
        flat = Joint(CT, np.full((27, 26), 1 / 26))
        error.append(abs(flat.compute(labels, allow)["score"] - 1))
        obs.domain.cache_clear()
        flat.domain.cache_clear()
    assert max(error) < 1e-9
    checks = {
        "error": max(error),
        "comparisons": len(error),
        "synthetic": len(bank),
        "enumerated": brute(model),
    }
    print(checks)
    (HERE / "verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
