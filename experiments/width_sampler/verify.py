"""H251　保存した鍵と全97字、最高点、採点の順列と経路積分を照合。"""

import gzip
import json
from collections import Counter

import numpy as np
from scipy.integrate import simpson

from experiments.width_linked_digraph.verify import reencrypt
from experiments.width_markov.verify import synthetic
from experiments.width_sampler.run import BURN, COUNT, STEPS, design_runs, summarize
from experiments.width_sampler.runner import (
    AZ,
    CT,
    HERE,
    PUBLIC,
    STYLES,
    N,
    U,
    fixtures,
    material,
)


def table(code):
    return {
        "codes": ["".join(dict.fromkeys(code[i : i + 2] for i in range(s, N - 1, 2))) for s in (0, 1)],
        "single": [code[-1], code[0]],
    }


def checked_order(code, style, row):
    order = [j - 1 for j in row["order"]]
    assert sorted(order) == list(range(N))
    assert all(order[i] == i for i in PUBLIC)
    assert Counter(code) == Counter(code[j] for j in order)
    assert all(
        (i - j) % 2 == 0 and (AZ.index(code[i]) - AZ.index(code[j])) % 2 == 0
        for i, j in enumerate(order)
    )
    if row["kind"] not in ("shuffle", "mixed"):
        assert order == list(range(N))
    for s in STYLES[style][1]:
        freq = Counter(code[i : i + 2] for i in range(s, N - 1, 2))
        for i in range(s, N - 1, 2):
            if freq[code[i : i + 2]] > 1:
                assert order[i] == i and order[i + 1] == i + 1
    return order


def score(model, pt, order):
    s = 0.0
    for lo, hi in ((0, 21), (34, 63), (74, N)):
        prev = 26
        for i in order[lo:hi]:
            cur = AZ.index(pt[i])
            s += float(np.log(26 * model[prev, cur]))
            prev = cur
    return s


def validate(rows, strict=True):
    m, _ = material()
    errors = []
    n = 0
    examples = {k: e for k, e in fixtures()}
    for e in examples.values():
        synthetic(e)
    for r in rows:
        key = r["index"]
        code = CT if key is None else examples[key]["cipher"]
        order = checked_order(code, r["style"], r)
        if "example" in r:
            proof = r["example"]
            reencrypt(table(code), proof, code, STYLES[r["style"]][0], PUBLIC)
            assert set(STYLES[r["style"]][1]) <= set(proof["starts"])
            errors.append(abs(score(m, proof["pt"], order) - r["peak"]))
            n += 1
        else:
            assert r["kind"] == "relaxed"
        means = np.array(r["means"])
        assert len(means) == STEPS + 1
        errors.extend(
            [
                abs(simpson(means, dx=1 / STEPS) - r["logZ"]),
                abs(simpson(means[::2], dx=2 / STEPS) - r["coarse"]),
            ]
        )
        pr = np.array(r["marginals"])
        assert np.array_equal(pr.sum(axis=1), np.ones(len(U)))
        v = pr[U.index(40)]
        assert AZ[int(v.argmax())] == r["best41"] and v[0] == r["A"] == np.mean(r["blocks"])
        pair = np.array(r["pairs"]).reshape(26, 26) / COUNT
        assert np.array_equal(pair.sum(axis=1), pr[U.index(44)])
        assert np.array_equal(pair.sum(axis=0), pr[U.index(45)])
    if strict:
        assert len(rows) == len(list(design_runs()))
        for r, (kind, j, s, k, _) in zip(rows, design_runs(), strict=True):
            assert (r["kind"], r["rep"], r["style"], r["index"]) == (kind, j, s, k)
        assert json.loads(json.dumps(summarize(rows))) == json.loads((HERE / "results.json").read_text())
    assert max(errors) < 1e-8
    return {
        "count": len(rows),
        "witness": n,
        "hidden": len(examples),
        "max_error": max(errors),
        "burn": BURN,
        "sweeps": COUNT,
    }


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    meta = validate(rows)
    print(meta)
    (HERE / "verification.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
