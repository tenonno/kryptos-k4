"""H270　合成の外側を固定して全676組の置き換えを列挙し、H269と照合。"""

import gzip
import json
from itertools import product

import numpy as np

from experiments.width_four_joint.run import HERE as OTHER
from experiments.width_parity_pairs.model import N
from experiments.width_parity_pairs.verify import check_keys
from experiments.width_st_prefix.run import (
    AZ,
    CT,
    HERE,
    Joint,
    Pairs,
    fixtures,
    material,
    plans,
    symbols,
)
from experiments.width_st_prefix.summarize import analyze


def fixed(t, lm):
    clear = t["plain"]
    code = t["cipher"]
    odd = t["odd"]
    labels = np.array([[int(x in odd) for x in AZ]])
    q = [int(x in odd) for x in clear]
    eng = Joint(code, lm, split=(q, labels))
    sampler = Pairs(eng, symbols(code, 0), False)
    chars = [np.array([AZ.index(x)]) for x in clear]
    sampler.adjust(np.ones(1), chars, np.zeros(1, int))
    clear_pairs = [clear[i : i + 2] for i in range(0, N - 1, 2)]
    cipher_pairs = [code[i : i + 2] for i in range(0, N - 1, 2)]
    z = np.zeros((26, 26))
    for a, b in product(range(26), repeat=2):
        if (AZ[a] in odd) != bool(q[40]) or (AZ[b] in odd) != bool(q[41]):
            continue
        candidate = AZ[a] + AZ[b]
        if all(
            (candidate == x) == (cipher_pairs[20] == y)
            for j, (x, y) in enumerate(zip(clear_pairs, cipher_pairs, strict=True))
            if j != 20
        ):
            z[a, b] = lm[AZ.index(clear[39]), a] * lm[a, b] * lm[b, AZ.index(clear[42])]
    return float(np.max(np.abs(z.ravel() / z.sum() - sampler.masses))), sampler.unique


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    tests = fixtures()
    check_keys(tests)
    out = json.loads((HERE / "results.json").read_text())
    assert out == analyze(rows, tests)
    for r, (kind, j, c) in zip(rows, plans(tests), strict=True):
        assert (kind, j, c) == (r["kind"], r["index"], r["code"])
        ref = tests[j]["cipher"] if kind in ("synthetic", "mixed") else CT
        assert sorted(ref) == sorted(c) and c[40:44] == ref[40:44]
        assert all((AZ.index(a) - AZ.index(b)) % 2 == 0 for a, b in zip(ref, c, strict=True))
        if r["status"] == "ok":
            assert abs(sum(r["p"]) - 1) < 1e-10 and min(r["p"]) >= 0
    lm, _ = material()
    scores = [fixed(t, lm) for t in tests if t["start"] == 0]
    error = max(e[0] for e in scores)
    assert error < 1e-12
    p = out["precise"]
    assert p["drawn_error"] < 0.02
    with gzip.open(OTHER / "samples.json.gz", "rt") as f:
        alt = [
            r["cases"][0]
            for r in json.load(f)
            if r["kind"] == "precise" and r["word"] == "ANST" and r["mode"] == "parity"
        ]
    assert len(alt) == 8
    target = sum(c["value"] for c in alt) / sum(c["den"] for c in alt)
    diff = abs(p["probabilities"]["AN"] - target)
    sigma = float(
        np.hypot(np.std([c["p"] for c in alt], ddof=1), np.std(p["AN_each"], ddof=1)) / np.sqrt(8)
    )
    assert diff < 6 * sigma
    checks = {
        "confirmed": len(scores),
        "unique": sum(int(e[1]) for e in scores),
        "error": error,
        "H269": target,
        "difference": diff,
        "stderr": sigma,
        "records": len(rows),
    }
    (HERE / "verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")
    print(checks)


if __name__ == "__main__":
    main()
