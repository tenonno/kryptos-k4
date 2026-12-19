"""H255　同じ行の未共有の刻字を動かして二字組の条件を組み立て直す。"""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.width_domains.filters import moves
from experiments.width_joint.engine import variables
from experiments.width_sampler import runner
from experiments.width_sampler.run import BURN, COUNT, STEPS
from experiments.width_sampler.runner import (
    AZ,
    CT,
    FULL,
    PUBLIC,
    STYLES,
    Design,
    N,
    Problem,
    fixtures,
    material,
)

HERE = Path(__file__).resolve().parent
SEED = 25541
DRAWS = 39


def repeat(code, style):
    markers = []
    for s in STYLES[style][1]:
        lookup = {}
        for i in range(s, N - 1, 2):
            j = lookup.setdefault(code[i : i + 2], i)
            if i != j:
                markers.append((s, j, i))
    return markers


def design(code, style):
    w, _starts = STYLES[style]
    return Problem(code, w, True, True, style.rstrip("0123456789"), PUBLIC).prepare()


def bins(code, style):
    rows = design(code, style).key
    labels, _ = variables(code, style)
    groups = defaultdict(list)
    for b in moves(code, style, labels):
        for i in b:
            groups[rows[i % len(rows)], AZ.index(code[i]) % 2].append(i)
    return [g for g in groups.values() if len(g) > 1]


def shuffle(code, style, groups, seed):
    rng = Random(seed)
    marks = repeat(code, style)
    for trial in range(1, 10001):
        perm = FULL.copy()
        for g in groups:
            for i, j in zip(g, rng.sample(g, len(g)), strict=True):
                perm[i] = j
        new = "".join(code[j] for j in perm)
        if repeat(new, style) == marks:
            return new, trial
    return None, 10000


def job(code, style, idx, j, k, m, groups):
    seed = SEED * 1000 + k
    candidate, trial = shuffle(code, style, groups, seed)
    result = {
        "style": style,
        "index": idx,
        "draw": j,
        "trial": trial,
        "cipher": candidate,
        "seed": seed,
        "movable": sum(map(len, groups)),
    }
    if candidate is None:
        return result | {"status": "unknown_draw"}
    base = design(code, style)
    state = design(candidate, style)
    result.update(distance=sum(x != y for x, y in zip(code, candidate, strict=True)))
    if isinstance(state, str):
        return result | {"status": "impossible", "reason": state}

    def groupkey(o):
        return [o.key[i % len(o.key)] for i in range(len(code))]

    assert groupkey(state) == groupkey(base)
    assert Counter(zip(groupkey(state), candidate, strict=True)) == Counter(
        zip(groupkey(base), code, strict=True)
    )
    d = Design(candidate, style, m)
    try:
        out = d.sample(seed, STEPS, BURN, COUNT)
    except ValueError as exc:
        if isinstance(exc.args[0], tuple) and exc.args[0][0] == "initial":
            return result | {"status": "unknown_start"}
        raise
    result.update(status="ok", **out)
    return result


def known():
    with gzip.open(runner.HERE / "samples.json.gz", "rt") as f:
        return json.load(f)


def describe(records, old):
    out = {}
    for s in STYLES:
        actual = [r for r in old if r["style"] == s and r["kind"] == "actual"]
        original = actual[0]
        positives = {r["index"]: r for r in old if r["style"] == s and r["kind"] == "synthetic"}
        trial = [r for r in records if r["style"] == s and r["index"] is None]
        paired = [r for r in records if r["style"] == s and r["index"] is not None]
        valid = [r for r in trial if r["status"] == "ok"]

        def beaten(d, r):
            return r["status"] == "impossible" or (r["status"] == "ok" and d["logZ"] > r["logZ"])

        def pair(v):
            p = v["pairs"]
            b = p.index(max(p))
            return AZ[b // 26] + AZ[b % 26]

        preds = Counter()
        for r in valid:
            preds["A_first"] += int(r["best41"] == "A")
            preds["A_above"] += int(r["A"] >= original["A"])
            preds["pair_" + pair(r)] += 1
            p = r["marginals"][runner.U.index(42)]
            preds["43_" + AZ[p.index(max(p))]] += 1
        out[s] = {
            "movable": trial[0]["movable"] if trial else 0,
            "empty": sum(r.get("distance") == 0 for r in trial),
            "distances": [r.get("distance") for r in trial],
            "positive_score": [a["logZ"] for a in actual],
            "controls": [r["logZ"] for r in valid],
            "status": dict(Counter(r["status"] for r in trial)),
            "tail": [(1 + sum(not beaten(a, r) for r in trial)) / (1 + len(trial)) for a in actual],
            "predictions": dict(preds),
            "A": [r["A"] for r in valid],
            "calibration": {
                "status": dict(Counter(r["status"] for r in paired)),
                "wins": sum(beaten(positives[r["index"]], r) for r in paired),
                "same": sum(r.get("distance") == 0 for r in paired),
                "negative_right": sum(
                    r.get("best41") == positives[r["index"]]["true41"] for r in paired
                ),
                "positive_right": sum(
                    positives[r["index"]]["best41"] == positives[r["index"]]["true41"] for r in paired
                ),
            },
        }
    return out


def save(records):
    path = HERE / "samples.json.gz"
    tmp = path.with_suffix(".tmp")
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as f:
        f.write(json.dumps(records, separators=(",", ":")).encode())
    tmp.replace(path)


def planned():
    for s in STYLES:
        groups = bins(CT, s)
        for j in range(DRAWS):
            yield CT, s, None, j, groups
    for k, e in fixtures():
        yield e["cipher"], e["style"], k, 0, bins(e["cipher"], e["style"])


def main():
    runner.BIN = runner.BIN.with_name("h255" + runner.BIN.suffix)
    runner.compile_engine()
    m, _ = material()
    records = []
    start = perf_counter()
    for k, (code, style, idx, j, groups) in enumerate(planned()):
        row = job(code, style, idx, j, k, m, groups)
        records.append(row)
        if k % 3 == 2:
            save(records)
        if (k + 1) % 13 == 0:
            print(
                k + 1,
                style,
                Counter(r["status"] for r in records),
                round(perf_counter() - start),
                flush=True,
            )
    save(records)
    report = describe(records, known())
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for s, r in report.items():
        print(s, r["tail"], r["calibration"])


if __name__ == "__main__":
    main()
