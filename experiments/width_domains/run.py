"""H250　強制される等号の配置を変えず、英字連鎖と独立な英字分布を比較。"""

import gzip
import json
import time
from collections import Counter
from random import Random

import numpy as np

from experiments.width_domains.filters import (
    AZ,
    CT,
    FULL,
    HERE,
    SEED,
    STYLES,
    N,
    U,
    base_pairs,
    domains,
    draw,
    moves,
    variables,
)
from experiments.width_joint.engine import Joint
from experiments.width_markov.constraints import HERE as SOURCE
from experiments.width_markov.constraints import material


def independent(eng, labels, allow):
    score = np.ones(len(eng.parts))
    for v, n in Counter(labels[i] for i in U).items():
        i = next(j for j in U if labels[j] == v)
        d = eng.domain(eng.q[i], allow[i])
        score *= (eng.start[d] ** n).mean(axis=1)
    return float(score.mean())


def measure(code, style, model, k, spec, truth=None):
    actual = truth is None
    eng = Joint(code, model)
    if actual:
        labels, a0 = variables(code, style)
        allowed = [spec["permitted"][str(i + 1)] if i in U else a0[i] for i in range(N)]
    else:
        labels, allowed, _ = domains(code, style)
    bins = moves(code, style, labels)
    main = eng.compute(labels, allowed, want=U if actual else [40])
    assert main["done"]
    score = main["score"]
    out = {
        "style": style,
        "movable": sum(map(len, bins)),
        "score": score,
        "best": AZ[int(np.argmax(main["marg"][40]))],
    }
    if actual:
        results = {}
        base = base_pairs(code, style)
        for category, ids, a in [
            ("q", FULL, [AZ] * N),
            ("direct", base[0], base[1]),
            ("joint", labels, a0),
            ("complete", labels, allowed),
        ]:
            markov = score if category == "complete" else eng.compute(ids, a)["score"]
            single = independent(eng, ids, a)
            results[category] = {"markov": markov, "stationary": single, "relative": markov / single}
        out["models"] = results
        out["marginal"] = {
            i + 1: dict(zip(AZ, p.tolist(), strict=True)) for i, p in main["marg"].items()
        }
        out["removed"] = {
            i + 1: "".join(
                x for x in a0[i] if x not in allowed[i] and (eng.parts[:, AZ.index(x)] == eng.q[i]).any()
            )
            for i in U
        }
        out["removed"] = {i: x for i, x in out["removed"].items() if x}
    else:
        out["truth"] = truth
        assert main["marg"][40][AZ.index(truth)] > 0
    neg = []
    for z in range(99 if actual else 1):
        order = draw(code, bins, Random(SEED + 1000 * k + z))
        d = eng.compute(labels, allowed, order, want=[] if actual else [40])
        if not d["done"]:
            neg.append({"width": d["width"]})
            continue
        item = {"ratio": d["score"] / score}
        if not actual:
            item["best"] = AZ[int(np.argmax(d["marg"][40]))]
        neg.append(item)
    out["negative"] = neg
    eng.domain.cache_clear()
    return out


def summarize(actual, positives):
    for s, r in actual.items():
        trials = r["negative"]
        valid = [t["ratio"] for t in trials if "ratio" in t]
        r["control"] = {
            "valid": len(valid),
            "higher_and_ties": sum(v >= 1 - 1e-10 for v in valid),
            "tail_upper": 1 - sum(v < 1 - 1e-10 for v in valid) / (len(trials) + 1),
            "median_ratio": float(np.median(valid)),
        }
        count = Counter()
        for p in positives:
            if p["style"] != s:
                continue
            count["n"] += 1
            n = p["negative"][0]
            if "ratio" not in n:
                count["unknown"] += 1
                continue
            count["win"] += int(n["ratio"] < 1 - 1e-10)
            count["tie"] += int(abs(n["ratio"] - 1) < 1e-10)
            count["right"] += int(p["best"] == p["truth"])
            count["negative_right"] += int(n["best"] == p["truth"])
        r["positive"] = dict(count)


def main():
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    spec = json.loads((HERE / "domains.json").read_text())
    model, _ = material()
    t = time.perf_counter()
    actual = {}
    for j, s in enumerate(STYLES):
        r = measure(CT, s, model, j, spec[s])
        actual[s] = r
        print(s, r["models"], round(time.perf_counter() - t), flush=True)
        (HERE / "results.json").write_text(
            json.dumps({"actual": actual}, indent=2) + "\n", encoding="utf8"
        )
    pos = []
    for k, entry in enumerate(bank):
        pos.append(
            measure(entry["cipher"], entry["style"], model, k + len(STYLES), None, entry["plain"][40])
        )
        if (k + 1) % 24 == 0:
            print(k + 1, round(time.perf_counter() - t), flush=True)
    summarize(actual, pos)
    (HERE / "results.json").write_text(
        json.dumps({"actual": actual, "synthetic": pos}, indent=2) + "\n", encoding="utf8"
    )
    for s, r in actual.items():
        print(s, r["control"], r["positive"])


if __name__ == "__main__":
    main()
