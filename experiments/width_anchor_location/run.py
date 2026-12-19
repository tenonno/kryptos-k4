"""H265　公開に触れる反復が現れる場所を伏せ、候補ごとに同じ予算を使う。"""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from experiments.width_parity_pairs.model import (
    AZ,
    CT,
    FULL,
    PUBLIC,
    Joint,
    N,
    evaluate,
)
from experiments.width_parity_pairs.run import DRAWS, PRECISE, fixtures, material

HERE = Path(__file__).resolve().parent
SEED = 26514


def layout(code, s):
    pairs = {i: code[i : i + 2] for i in range(s, N - 1, 2)}
    freq = Counter(pairs.values())
    valid = {i for i in pairs if i not in PUBLIC and i + 1 not in PUBLIC}

    def parity(v):
        return tuple(AZ.index(x) % 2 for x in v)

    for i, v in pairs.items():
        if i in valid or freq[v] != 2:
            continue
        same = [j for j in valid if pairs[j] == v]
        if not same:
            continue
        unique = sorted(j for j in valid if freq[pairs[j]] == 1 and parity(pairs[j]) == parity(v))
        if not unique:
            continue
        real = same[0]
        pool = sorted(unique + [real])
        tokens = sorted(pairs[j] for j in unique)
        # どの元の配置から出発しても、全く同じ代表の配列を作る。
        candidates = {}
        for site in pool:
            a = list(code)
            new = iter(tokens)
            for k in pool:
                a[k : k + 2] = v if k == site else next(new)
            candidates[site + 1] = "".join(a)
        return i + 1, real + 1, candidates
    return None


def assess(code, s, model, seed, fine=0):
    plan = layout(code, s)
    if not plan:
        return {"status": "none"}
    anchor, answer, choices = plan
    eng = Joint(code, model)
    base = eng.compute(FULL, [AZ] * N)["score"]
    cells = {}
    for k, (site, obs) in enumerate(choices.items()):
        engine = Joint(obs, model)
        assert eng.q == engine.q
        z = evaluate(obs, s, engine, base, seed + k, PRECISE if fine else DRAWS, alt=fine == 2)
        cells[str(site)] = {"observed": obs, **z}
        engine.domain.cache_clear()
    eng.domain.cache_clear()
    meta = {"anchor": anchor, "answer": answer, "cells": cells}
    if not all("ratio" in item for item in cells.values()):
        return {**meta, "status": "unclear"}
    p = [item["ratio"] for item in cells.values()]
    if not sum(p):
        return {**meta, "status": "empty"}
    v = cells[str(answer)]["ratio"]
    return {
        **meta,
        "status": "ok",
        "p": v / sum(p),
        "n": len(p),
        "rank": 1 + sum(a > v for a in p),
        "best": p.count(v) == 1 and v == max(p),
        "gain": len(p) * v / sum(p),
    }


def inputs(tests):
    for s in [0, 1]:
        yield "actual", s, s, CT, 0
    for i, test in enumerate(tests):
        yield "synthetic", i, test["start"], test["cipher"], 0
    for repeat in (1, 2):
        for s in [0, 1]:
            yield "precise", s, s, CT, repeat


def save(rows):
    tmp = HERE / "samples.tmp"
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    tmp.replace(HERE / "samples.json.gz")


def main():
    m, _ = material()
    tests = fixtures()
    t = perf_counter()
    rows = []
    if "--resume" in sys.argv:
        with gzip.open(HERE / "samples.json.gz", "rt") as f:
            rows = json.load(f)
    for k, (kind, index, s, code, fine) in enumerate(inputs(tests)):
        seed = SEED * 10000 + k * 100
        info = {"kind": kind, "index": index, "s": s, "code": code, "seed": seed, "fine": fine}
        if k < len(rows):
            assert all(rows[k][key] == v for key, v in info.items())
            continue
        r = assess(code, s, m, seed, fine)
        rows.append({**info, **r})
        save(rows)
        print(
            k,
            kind,
            r["status"],
            r.get("n"),
            r.get("rank"),
            round(r.get("gain", 0), 3),
            round(perf_counter() - t),
            flush=True,
        )


if __name__ == "__main__":
    main()
