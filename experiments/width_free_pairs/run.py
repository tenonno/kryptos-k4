"""H267　刻字の偶奇を使わず、676対の全単射と英字連鎖を組み合わせる。"""

import gzip
import json
import sys
from math import exp, log
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from experiments.width_parity_pairs.model import (
    AZ,
    TARGETS,
    Joint,
    N,
    Sample,
    U,
    symbols,
)
from experiments.width_parity_pairs.run import (
    CT,
    DRAWS,
    PRECISE,
    REPS,
    SHUFFLES,
    material,
)
from experiments.width_parity_pairs.run import fixtures as original

HERE = Path(__file__).resolve().parent
SEED = 26744
ALPHABET = [a + b for a in AZ for b in AZ]


def estimate(code, lm, s, seed, n, alternate=False, prune=True):
    data = symbols(code, s)
    if data is None:
        return {"status": "impossible", "ratio": 0.0}
    labels, pairs, _, _, allowed = data
    # 同じ26字を使用する1種類の領域とし、実物から分割を作らない。
    eng = Joint(code, lm, split=([0] * N, np.zeros((1, 26), dtype=int)))
    d = eng.compute(labels, allowed)
    if not d["done"]:
        return {"status": "width"}
    sampler = Sample(eng, data, alternate)
    if sampler.width > 4:
        return {"status": "width"}
    val = (
        log(d["score"])
        + (sampler.n - len(U)) * log(26)
        + 48 * log(676)
        - sum(log(676 - i) for i in range(len(pairs)))
    )
    scale = exp(val)
    avg, ss, hist, error = sampler.estimate(d["per_part"], np.random.default_rng(seed), n, prune)
    eng.domain.cache_clear()
    if avg <= 0:
        return {"status": "empty"}
    return {
        "status": "ok",
        "width": sampler.width,
        "ratio": avg * scale,
        "before": scale,
        "survival": avg,
        "ess": n * avg**2 / ss,
        "se": scale * (max(0, ss - avg**2) / (n - 1)) ** 0.5,
        "check": error,
        "marginal": {
            str(i): dict(zip(AZ, v.tolist(), strict=True))
            for i, v in zip(TARGETS, hist / avg, strict=True)
        },
    }


def fixtures():
    rng = Random(SEED)
    for case in original():
        text = case["plain"]
        s = case["start"]
        table = rng.sample(ALPHABET, len(ALPHABET))
        single = "".join(rng.sample(AZ, len(AZ)))
        crypt = dict(zip(ALPHABET, table, strict=True))
        c = "".join(crypt[text[i : i + 2]] for i in range(s, N - 1, 2))
        solo = single[AZ.index(text[0 if s else -1])]
        yield {
            "start": s,
            "plain": text,
            "key": "".join(table),
            "single": single,
            "cipher": solo + c if s else c + solo,
        }


def inputs(tests):
    rng = Random(SEED + 1)

    def moved(c):
        a = list(c)
        for j, k in zip(U, rng.sample(U, len(U)), strict=True):
            a[j] = c[k]
        return "".join(a)

    yield "actual", 0, CT
    for j in range(SHUFFLES):
        yield "negative", j, moved(CT)
    for i, t in enumerate(tests):
        yield "synthetic", i, t["cipher"]
        yield "mixed", i, moved(t["cipher"])
    for j in range(REPS):
        yield "precise", j, CT


def save(rows, tests):
    tmp = HERE / "samples.tmp"
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as f:
        f.write(json.dumps({"records": rows, "secrets": tests}, separators=(",", ":")).encode())
    tmp.replace(HERE / "samples.json.gz")


def main():
    lm, _ = material()
    tests = list(fixtures())
    rows = []
    if "--resume" in sys.argv:
        with gzip.open(HERE / "samples.json.gz", "rt") as f:
            data = json.load(f)
        assert data["secrets"] == tests
        rows = data["records"]
    t = perf_counter()
    for k, (kind, index, code) in enumerate(inputs(tests)):
        seed = SEED * 10000 + 2 * k
        fine = kind == "precise"
        meta = {"kind": kind, "index": index, "code": code, "seed": seed}
        if k < len(rows):
            assert all(rows[k][a] == b for a, b in meta.items())
            continue
        cases = [
            estimate(code, lm, s, seed + s, PRECISE if fine else DRAWS, fine and index % 2 == 1)
            for s in range(2)
        ]
        rows.append({**meta, "cases": cases})
        if k == 0 or k % 10 == 9 or fine:
            save(rows, tests)
            print(
                k,
                kind,
                [round(v.get("ratio", -1), 4) for v in cases],
                round(perf_counter() - t),
                flush=True,
            )


if __name__ == "__main__":
    main()
