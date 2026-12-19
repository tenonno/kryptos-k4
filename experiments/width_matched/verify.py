"""H255　刻字対の位置、行集合、保存した全長鍵、最高点の検算。"""

import gzip
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.integrate import simpson

from experiments.width_linked_digraph.verify import infer, reencrypt
from experiments.width_markov.constraints import U, edges
from experiments.width_markov.verify import synthetic
from experiments.width_matched.run import (
    AZ,
    COUNT,
    HERE,
    PUBLIC,
    STEPS,
    STYLES,
    N,
    describe,
    fixtures,
    known,
    material,
    planned,
)
from experiments.width_sampler.verify import score, table


def match_positions(c, starts):
    hits = []
    for s in starts:
        occurrences = defaultdict(list)
        for j in range(s, N - 1, 2):
            occurrences[c[j : j + 2]].append(j)
        hits.extend(v for v in occurrences.values() if len(v) > 1)
    return sorted(hits)


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    models, _ = material()
    tested = 0
    errs = []
    for r, (c, s, k, j, groups) in zip(rows, planned(), strict=True):
        assert r["style"] == s and r["draw"] == j and r["index"] == k
        w, starts = STYLES[s]
        new = r["cipher"]
        if new is None:
            assert r["status"] == "unknown_draw"
            continue
        graph = edges(c, w, starts, PUBLIC)
        assert Counter(zip(c, graph, strict=True)) == Counter(zip(new, graph, strict=True))
        assert all(c[i] == new[i] for i in PUBLIC)
        assert all(AZ.index(c[i]) % 2 == AZ.index(new[i]) % 2 for i in U)
        original = match_positions(c, starts)
        assert original == match_positions(new, starts)
        for pair in original:
            assert all(c[i : i + 2] == new[i : i + 2] for i in pair)
        seen = Counter((graph[i], c[i]) for i in U)
        assert all(c[i] == new[i] for i in U if seen[graph[i], c[i]] > 1)
        test = infer(new, w, "latin_q", s.rstrip("0123456789"), PUBLIC)
        if r["status"] == "impossible":
            assert test is None
            continue
        assert test is not None
        if r["status"] == "unknown_start":
            continue
        assert r["status"] == "ok"
        proof = r["example"]
        reencrypt(table(new), proof, new, w, PUBLIC)
        assert all(a in proof["starts"] for a in starts)
        errs.extend(
            [
                abs(score(models, proof["pt"], range(N)) - r["peak"]),
                abs(simpson(r["means"], dx=1 / STEPS) - r["logZ"]),
            ]
        )
        p = np.array(r["marginals"])
        assert np.all(p.sum(1) == 1)
        assert r["A"] == p[U.index(40), 0]
        pairs = np.array(r["pairs"]).reshape(26, 26) / COUNT
        assert np.array_equal(pairs.sum(1), p[U.index(44)])
        assert np.array_equal(pairs.sum(0), p[U.index(45)])
        tested += 1
    for _, e in fixtures():
        synthetic(e)
    assert describe(rows, known()) == json.loads((HERE / "results.json").read_text())
    assert max(errs) < 1e-8
    stats = {"trials": len(rows), "keys": tested, "positives": len(fixtures()), "error": max(errs)}
    (HERE / "verification.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    print(stats)


if __name__ == "__main__":
    main()
