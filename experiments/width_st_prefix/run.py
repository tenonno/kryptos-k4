"""H270　41〜42を取り直す条件付き分布を外側の標本にわたり平均する。"""

import gzip
import json
import sys
from pathlib import Path
from random import Random
from time import perf_counter, sleep

import numpy as np

from experiments.width_parity_pairs.model import AZ, CT, Joint, Sample, U, symbols
from experiments.width_parity_pairs.run import (
    DRAWS,
    PRECISE,
    REPS,
    SHUFFLES,
    fixtures,
    material,
)

HERE = Path(__file__).resolve().parent
SEED = 27041


class Pairs(Sample):
    def __init__(self, eng, spec, alt):
        super().__init__(eng, spec, alt, targets=[41, 42])
        self.masses = np.zeros(676)
        self.unique = self.labels.count(self.labels[40]) == 1
        self.others = [a for a, b in spec[1] if a != 40]
        self.t = eng.matrix

    def adjust(self, weights, chars, part_ids):
        def at(j):
            return np.broadcast_to(chars[self.labels[j]], len(weights))

        given = 26 * at(40) + at(41)
        if not self.unique:
            self.masses += np.bincount(given, weights=weights, minlength=676)
            return weights
        t = self.t
        l, r = at(39), at(42)
        used = np.column_stack([at(i) * 26 + at(i + 1) for i in self.others])
        for idx in range(0, len(weights), 512):
            selected = slice(idx, idx + 512)
            w = weights[selected]
            labels = self.eng.parts[part_ids[selected]]
            a = t[l[selected], :] * (labels == self.eng.q[40])
            b = t[:, r[selected]].T * (labels == self.eng.q[41])
            matrix = (a[:, :, None] * t[None, :, :] * b[:, None, :]).reshape(len(w), 676)
            rr = np.arange(len(w))
            matrix[rr[:, None], used[selected]] = 0
            assert np.all(matrix[rr, given[selected]][w > 0] > 0)
            z = matrix.sum(axis=1)
            assert np.all(z[w > 0] > 0)
            prob = matrix / np.where(z > 0, z, 1)[:, None]
            self.masses += w @ prob
        return weights


def trial(code, lm, seed, n, alt):
    spec = symbols(code, 0)
    if spec is None:
        return {"status": "impossible"}
    eng = Joint(code, lm)
    d = eng.compute(spec[0], spec[-1])
    if not d["done"]:
        return {"status": "width"}
    estimator = Pairs(eng, spec, alt)
    if estimator.width > 4:
        return {"status": "width"}
    m, ss, h, err = estimator.estimate(d["per_part"], np.random.default_rng(seed), n)
    eng.domain.cache_clear()
    if m <= 0:
        return {"status": "empty"}
    p = estimator.masses / (m * n)
    assert abs(sum(p) - 1) < 1e-10
    v = float(p[26 * AZ.index("A") + AZ.index("N")])
    return {
        "status": "ok",
        "unique": estimator.unique,
        "p": p.tolist(),
        "mass": m,
        "ess": n * m * m / ss,
        "marginal_drawn": (h / m).tolist(),
        "check": err,
        "AN": v,
        "rank": 1 + int((p > v + 1e-12).sum()),
    }


def plans(tests):
    rng = Random(SEED)

    def shuffled(code):
        letters = list(code)
        for b in (0, 1):
            movable = [i for i in U if not 40 <= i <= 43 and AZ.index(code[i]) % 2 == b]
            for j, k in zip(movable, rng.sample(movable, len(movable)), strict=True):
                letters[j] = code[k]
        return "".join(letters)

    yield "actual", 0, CT
    for i in range(SHUFFLES):
        yield "negative", i, shuffled(CT)
    for i, t in enumerate(tests):
        if t["start"] == 0:
            yield "synthetic", i, t["cipher"]
            yield "mixed", i, shuffled(t["cipher"])
    for i in range(REPS):
        yield "precise", i, CT


def save(rows):
    tmp = HERE / "samples.tmp"
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    for k in range(8):
        try:
            tmp.replace(HERE / "samples.json.gz")
            return
        except PermissionError:
            if k == 7:
                raise
            sleep(0.15 * (k + 1))


def main():
    m, _ = material()
    tests = fixtures()
    t = perf_counter()
    rows = []
    if "--resume" in sys.argv:
        with gzip.open(HERE / "samples.json.gz", "rt") as f:
            rows = json.load(f)
    for k, (kind, j, code) in enumerate(plans(tests)):
        info = {"kind": kind, "index": j, "code": code, "seed": SEED * 10000 + k}
        if k < len(rows):
            assert all(rows[k][a] == b for a, b in info.items())
            continue
        fine = kind == "precise"
        result = trial(code, m, info["seed"], PRECISE if fine else DRAWS, fine and j % 2 == 1)
        rows.append({**info, **result})
        if k % 10 == 9 or k == 0 or fine:
            save(rows)
            print(k, kind, result.get("AN"), result.get("rank"), round(perf_counter() - t), flush=True)


if __name__ == "__main__":
    main()
