"""H269　4文字を指定する前後で全平文と表を足した重みを比較。"""

import gzip
import json
import sys
from math import exp, log
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.width_free_pairs.run import HERE as FREE
from experiments.width_parity_pairs.model import (
    AZ,
    FULL,
    PUBLIC,
    Joint,
    N,
    Sample,
    U,
    normalize,
    symbols,
)
from experiments.width_parity_pairs.model import HERE as PART
from experiments.width_parity_pairs.run import DRAWS, PRECISE, material

HERE = Path(__file__).resolve().parent
SEED = 26941
SOURCES = {"parity": PART, "free": FREE}


def evidence(code, lm, mode, pins):
    if mode == "parity":
        full = Joint(code, lm)
        q = full.q
        good = np.ones(len(full.parts), bool)
        for j, x in pins.items():
            good &= full.parts[:, AZ.index(x)] == q[j]
        if not good.any():
            return None, 0.0, 0.0
        base = full.compute(FULL, [AZ] * N)["score"]
        full.domain.cache_clear()
        return Joint(code, lm, split=(q, full.parts[good])), base, float(good.mean())
    return Joint(code, lm, split=([0] * N, np.zeros((1, 26), int))), 1.0, 1.0


def baseline(code, lm, mode, pins):
    eng, base, frac = evidence(code, lm, mode, pins)
    if not eng:
        return 0.0
    allowed = [pins.get(i, AZ) for i in range(N)]
    score = eng.compute(FULL, allowed)["score"]
    eng.domain.cache_clear()
    return frac * score / base / (13 if mode == "parity" else 26) ** len(pins)


def calc(code, lm, mode, s, pins, seed, n, alt=False):
    spec = symbols(code, s, known_letters={**PUBLIC, **pins})
    if spec is None:
        return {"status": "impossible", "value": 0.0}
    eng, base, frac = evidence(code, lm, mode, pins)
    if not eng:
        return {"status": "impossible", "value": 0.0}
    labels, pairs, classes, _, allowed = spec
    score = eng.compute(labels, allowed)
    if not score["done"]:
        return {"status": "width"}
    proc = Sample(eng, spec, alt, targets=[41])
    if proc.width > 4:
        return {"status": "width"}
    if mode == "parity":
        factor = normalize(classes, base, score["score"], proc.n)
    else:
        factor = (
            log(score["score"])
            + (proc.n - len(U)) * log(26)
            + 48 * log(676)
            - sum(log(676 - j) for j in range(len(pairs)))
        )
    scale = frac * exp(factor)
    mean, ss, _, err = proc.estimate(score["per_part"], np.random.default_rng(seed), n)
    eng.domain.cache_clear()
    if mean <= 0:
        return {"status": "empty"}
    return {
        "status": "ok",
        "value": scale * mean,
        "se": scale * (max(0, ss - mean * mean) / (n - 1)) ** 0.5,
        "share": frac,
        "ess": n * mean * mean / ss,
        "check": err,
    }


def questions():
    for mode, path in SOURCES.items():
        with gzip.open(path / "samples.json.gz", "rt") as f:
            data = json.load(f)
        assert len(data["records"]) == 204
        for row in data["records"]:
            kind = row["kind"]
            if kind in ("synthetic", "mixed"):
                word = data["secrets"][row["index"]]["plain"][40:44]
            else:
                word = "ANST"
            yield mode, row, word
            if kind in ("actual", "precise"):
                yield mode, row, "ANDT"


def case(meta, row, lm):
    pins = dict(enumerate(meta["word"], 40))
    code = row["code"]
    precise = meta["kind"] == "precise"
    dist = baseline(code, lm, meta["mode"], pins)
    suffix = baseline(code, lm, meta["mode"], {k: v for k, v in pins.items() if k >= 42})
    answers = []
    for s, orig in enumerate(row["cases"]):
        val = calc(
            code,
            lm,
            meta["mode"],
            s,
            pins,
            meta["seed"] + s,
            PRECISE if precise else DRAWS,
            precise and row["index"] % 2 == 1,
        )
        item = {"base_status": orig["status"], **val}
        if "ratio" in orig:
            item["den"] = orig["ratio"]
            if orig["ratio"] > 0 and "value" in val:
                item["p"] = val["value"] / orig["ratio"]
        answers.append(item)
    return {"cases": answers, "baseline": dist, "suffix": suffix}


def save(rows):
    tmp = HERE / "samples.tmp"
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    tmp.replace(HERE / "samples.json.gz")


def main():
    lm, _ = material()
    t = perf_counter()
    rows = []
    if "--resume" in sys.argv:
        with gzip.open(HERE / "samples.json.gz", "rt") as f:
            rows = json.load(f)
    for k, (mode, old, word) in enumerate(questions()):
        meta = {
            "mode": mode,
            "kind": old["kind"],
            "index": old["index"],
            "word": word,
            "seed": SEED * 10000 + 2 * k,
        }
        if k < len(rows):
            assert all(rows[k][j] == v for j, v in meta.items())
            continue
        answer = case(meta, old, lm)
        rows.append({**meta, **answer})
        if k % 10 == 9 or meta["kind"] in ["actual", "precise"]:
            save(rows)
            print(
                k,
                mode,
                meta["kind"],
                word,
                [round(z.get("p", -1), 7) for z in answer["cases"]],
                round(perf_counter() - t),
                flush=True,
            )


if __name__ == "__main__":
    main()
