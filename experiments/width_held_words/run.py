"""H261　保留した語の刻字も入れ替えられる、同じ偶奇の陰性と比較。"""

import gzip
import json
import sys
from random import Random
from time import perf_counter

from experiments.width_held_words.model import (
    AZ,
    CAP,
    DRAWS,
    HERE,
    REFINE,
    SEED,
    SPLITS,
    evaluate,
)
from experiments.width_parity_pairs.run import CT, SHUFFLES, fixtures, material


def mixed(code, direction, rng):
    train, _held = SPLITS[direction]
    letters = list(code)
    for b in range(2):
        pos = [i for i, x in enumerate(code) if i not in train and AZ.index(x) % 2 == b]
        for i, j in zip(pos, rng.sample(pos, len(pos)), strict=True):
            letters[i] = code[j]
    return "".join(letters)


def plans(samples):
    rng = Random(SEED)
    for d in SPLITS:
        yield d, "actual", 0, CT
    for j in range(SHUFFLES):
        for d in SPLITS:
            yield d, "shuffle", j, mixed(CT, d, rng)
    for k, x in enumerate(samples):
        for d in SPLITS:
            yield d, "synthetic", k, x["cipher"]
            yield d, "mixed", k, mixed(x["cipher"], d, rng)
    for d in SPLITS:
        yield d, "precise", 0, CT


def report(records, tests):
    answer = {}
    for direct in SPLITS:
        group = [r for r in records if r["direction"] == direct]
        actual = next(r for r in group if r["kind"] == "actual")
        negatives = [r for r in group if r["kind"] == "shuffle"]
        precision = [r for r in group if r["kind"] == "precise"]
        entry = {"main": actual, "precise": precision}
        for name in ["chosen", "mixed"]:

            def picked(r, name=name):
                a = r["score"]
                if a["status"] != "ok":
                    return None
                return a["chosen"] if name == "chosen" else a["scores"][2]

            base = picked(actual)
            values = [picked(r) for r in negatives]
            high = sum(z >= base for z in values if z is not None)
            missing = values.count(None)
            entry[name] = {
                "value": base,
                "draws": len(values),
                "missing": missing,
                "higher": high,
                "tail": (high + missing + 1) / (len(values) + 1),
                "controls": values,
            }
        for kind in ("synthetic", "mixed"):
            by = []
            for start in (0, 1):
                sub = [v for v in group if v["kind"] == kind and tests[v["index"]]["start"] == start]
                ready = [v for v in sub if v["score"]["status"] == "ok"]
                stat = {
                    "n": len(sub),
                    "scored": len(ready),
                    "correct_start": sum(v["train"]["selected"] == start for v in sub),
                    "above_one": sum(v["score"]["chosen"] > 1 for v in ready),
                    "hits": {
                        k: sum(v["score"]["held_hits"][k][0] for v in ready)
                        for k in ("chosen", "parity", "mix")
                    },
                }
                by.append(stat)
            entry["positive" if kind == "synthetic" else "negative"] = by
        answer[direct] = entry
    return answer


def save(items):
    temp = HERE / "sample.tmp"
    with gzip.GzipFile(filename=str(temp), mode="wb", mtime=0) as f:
        f.write(json.dumps(items, separators=(",", ":")).encode())
    temp.replace(HERE / "samples.json.gz")


def main():
    m, _ = material()
    samples = fixtures()
    t = perf_counter()
    dest = HERE / "samples.json.gz"
    if "--resume" in sys.argv and dest.exists():
        with gzip.open(dest, "rt") as f:
            rows = json.load(f)
    else:
        rows = []
    for k, (d, kind, index, code) in enumerate(plans(samples)):
        seed = SEED * 10000 + 4 * k
        ps = SEED * 100 + (index + 1) * 2 if kind in ("synthetic", "mixed") else SEED * 100
        meta = {
            "direction": d,
            "kind": kind,
            "index": index,
            "code": code,
            "seed": seed,
            "part_seed": ps,
        }
        if k < len(rows):
            assert all(rows[k][a] == b for a, b in meta.items())
            continue
        fine = kind == "precise"
        ans = evaluate(code, m, d, seed, ps, None if fine else CAP, REFINE if fine else DRAWS)
        rows.append({**meta, **ans})
        if k < 2 or (k + 1) % 10 == 0 or fine:
            save(rows)
            print(k, d, kind, ans["score"].get("chosen"), round(perf_counter() - t), flush=True)
    r = report(rows, samples)
    (HERE / "results.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf8")
    for k, v in r.items():
        print(k, v["chosen"]["tail"], v["precise"][0]["score"])


if __name__ == "__main__":
    main()
