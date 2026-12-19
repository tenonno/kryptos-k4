"""H207　幅別の直接照合と、最初の一致の位置を固定して数える方法による検算。"""

import json
from itertools import combinations
from math import comb
from pathlib import Path

from experiments.anchors_unseen.run import np
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
CODE = list(map(AZ.index, CT))
FREE = np.array([i for i in range(len(CT)) if i not in PUBLIC])


def conditions():
    for fixed in (False, True):
        for w in range(2, 49, 2) if fixed else range(1, 49):
            obs = {i: [] for i in range(w)}
            for i in PUBLIC:
                obs[i % w].append(i)
            steps = {}
            for j, p in obs.items():
                steps[j] = [
                    d
                    for d in ([0] if fixed else range(w % 2, 26, 2))
                    if all(
                        (PUBLIC[u] == PUBLIC[v]) == ((CODE[u] - CODE[v] - (u - v) // w * d) % 26 == 0)
                        for u, v in combinations(p, 2)
                    )
                ]
            if not all(steps.values()):
                continue
            ids = []
            needles = []
            letters = {}
            for a in FREE.tolist():
                if len(steps[a % w]) != 1 or not obs[a % w]:
                    continue
                ids.append(a)
                found = set()
                for b in obs[a % w]:
                    y = (CODE[b] + (a - b) // w * steps[a % w][0]) % 26
                    found.add(y)
                    if y == CODE[a]:
                        letters[str(a + 1)] = PUBLIC[b]
                needles.append(sorted(found))
            yield ("fixed" if fixed else "progress") + str(w), ids, needles, letters


def main():
    data = json.loads((HERE / "results.json").read_text())
    ref = data["actual"]
    ntrials = ref["n"]
    trials = np.tile(np.array(CODE, dtype=np.uint8), (ntrials, 1))
    rng = np.random.default_rng(data["seed"])
    for start in range(1, ntrials, 5000):
        temp = trials[start : start + 5000]
        for b in (0, 1):
            keys = rng.random((len(temp), len(FREE)))
            subset = (np.array(CODE)[FREE] % 2) == b
            indexes = FREE[subset]
            temp[:, indexes] = np.array(CODE)[indexes][np.argsort(keys[:, subset], axis=1)]
    assert np.all((trials - trials[0]) % 2 == 0) and np.all(np.sort(trials, axis=1) == sorted(CODE))
    best = np.ones(ntrials)
    names = set()
    for name, ids, alphabet, predicted in conditions():
        names.add(name)
        entry = ref["models"][name]
        assert entry["predicted"] == predicted and entry["eligible"] == [i + 1 for i in ids]
        n = len(ids)
        first = np.full(ntrials, n)
        last = np.full(ntrials, -1)
        amount = np.zeros(ntrials, dtype=int)
        for j, (i, choices) in enumerate(zip(ids, alphabet, strict=True)):
            hit = np.isin(trials[:, i], choices)
            first[hit] = np.minimum(first[hit], j)
            last[hit] = j
            amount += hit
        span = np.maximum(0, last - first + 1)
        scores = np.ones((n + 1, n + 1))
        for h in range(2, n + 1):
            for s in range(h, n + 1):
                scores[h, s] = ((n - s + 1) * comb(s - 1, h - 1) + comb(s - 1, h)) / comb(n, h)
        measures = scores[amount, span]
        best = np.minimum(best, measures)
        assert measures[0] == entry["score"] and span[0] == entry["span"]
        assert sum(measures <= measures[0] + 1e-15) == entry["as_low"]
        assert np.bincount(amount).tolist() == entry["histogram"]
    assert names == set(ref["models"])
    assert np.sum(best <= best[0] + 1e-15) == ref["best_as_low"]
    print(len(names), min(best), best[0], ref["best_as_low"])


if __name__ == "__main__":
    main()
