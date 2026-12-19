"""H249　同じ表のマスを共有した幾何配置と移し替えの比較。"""

import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

from experiments.width_joint.engine import FULL, Joint, exchange, variables
from experiments.width_markov.constraints import AZ, CT, STYLES, N, U, material
from experiments.width_markov.constraints import HERE as SOURCE
from experiments.width_markov.run import Chain

HERE = Path(__file__).resolve().parent
SEED = 24941


def rank(v):
    return AZ[int(np.argmax(v))]


def negative(eng, labels, allowed, rng, accuracy):
    p = exchange(eng.q, rng)
    assert sorted(eng.code[i] for i in p) == sorted(eng.code)
    d = eng.compute(labels, allowed, p, [40] if accuracy else [])
    entry = {"width": d["width"]}
    if d["done"]:
        entry["score"] = d["score"]
        if accuracy:
            entry["best"] = rank(d["marg"][40])
    return entry


def inspect(eng, labels, allowed, d, ref):
    separate = eng.compute(FULL, allowed)
    counts = Counter(labels[i] for i in U)
    drops = []
    for a, b in counts.items():
        if b < 2:
            continue
        members = [i for i in U if labels[i] == a]
        copy = labels.copy()
        assert not any(i in members for i, x in enumerate(labels) if x != a)
        for i in members:
            copy[i] = N + i
        other = eng.compute(copy, allowed)
        assert other["done"]
        drops.append({"positions": [i + 1 for i in members], "factor": d["score"] / other["score"]})
    return {
        "reference": ref,
        "ratio": d["score"] / ref,
        "no_links": separate["score"] / ref,
        "marginal": {str(i + 1): dict(zip(AZ, d["marg"][i].tolist(), strict=True)) for i in U},
        "omit": drops,
    }


def prepare(code, style, model, k, truth):
    eng = Joint(code, model)
    labels, allowed = variables(code, style)
    d = eng.compute(labels, allowed, FULL, [40] if truth else U)
    out = {"width": d["width"], "style": style, "done": d["done"], "sample": k, "shuffle": []}
    if d["done"]:
        out.update(score=d["score"], best=rank(d["marg"][40]), fixed=(len(allowed[40]) == 1))
        if truth:
            out["truth"] = truth
            assert d["marg"][40][AZ.index(truth)] > 0
        else:
            base = Chain(model, code)
            out.update(inspect(eng, labels, allowed, d, base.reference))
            base.masks.cache_clear()
            print(style, out["ratio"], out["best"], flush=True)
    eng.domain.cache_clear()
    return out


def save(path, entries):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f:
        f.write(json.dumps(entries, separators=(",", ":")).encode())


def summary(data):
    report = {}
    for style in STYLES:
        subset = [x for x in data if x["style"] == style]
        actual = subset[0]
        trial = actual["shuffle"]
        ok = [z["score"] for z in trial if "score" in z]
        high = sum(v >= actual["score"] * (1 - 1e-10) for v in ok)
        missing = len(trial) - len(ok)
        pairs = Counter()
        for row in subset[1:]:
            if not row["done"]:
                pairs["failed_positive"] += 1
                continue
            first = row["shuffle"][0]
            if "best" in first:
                pairs["sample_count"] += 1
                pairs["correct"] += int(row["truth"] == row["best"])
                pairs["negative_correct"] += int(row["truth"] == first["best"])
                pairs["direct"] += int(row["fixed"])
                pairs["correct_free"] += int(row["truth"] == row["best"] and not row["fixed"])
            for m in row["shuffle"]:
                pairs["all"] += 1
                if "score" not in m:
                    pairs["missing"] += 1
                else:
                    pairs["wins"] += int(row["score"] > m["score"] * (1 + 1e-10))
        report[style] = {k: v for k, v in actual.items() if k != "shuffle"}
        report[style].update(
            negative={
                "n": len(trial),
                "missing": missing,
                "higher_ties": high,
                "tail_upper": (1 + high + missing) / (1 + len(trial)),
                "median_ratio": float(np.median(ok)) / actual["reference"] if ok else None,
            },
            positive=dict(pairs),
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=1)
    args = parser.parse_args()
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    examples = [(CT, s, None) for s in STYLES] + [
        (x["cipher"], x["style"], x["plain"][40]) for x in bank
    ]
    model, _ = material()
    dest = HERE / "samples.json.gz"
    start = time.perf_counter()
    if args.draws == 1:
        entries = []
    else:
        with gzip.open(dest, "rt") as f:
            entries = json.load(f)
        assert len(entries) == len(examples)
    for k, (code, style, truth) in enumerate(examples):
        if args.draws == 1:
            entries.append(prepare(code, style, model, k, truth))
        obj = entries[k]
        assert obj["style"] == style and obj["sample"] == k
        if obj["done"]:
            eng = Joint(code, model)
            labels, allowed = variables(code, style)
            for z in range(len(obj["shuffle"]), args.draws):
                rng = Random(SEED + k * 1000 + z)
                obj["shuffle"].append(negative(eng, labels, allowed, rng, z == 0 and truth is not None))
            eng.domain.cache_clear()
        if k < 3 or k % 8 == 2:
            print(k, round(time.perf_counter() - start, 2), flush=True)
        if k > 2 and k % 8 == 2 and args.draws > 1:
            save(dest, entries)
    save(dest, entries)
    r = summary(entries)
    (HERE / "results.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf8")
    for s, row in r.items():
        print(s, row["negative"], row["positive"], flush=True)


if __name__ == "__main__":
    main()
