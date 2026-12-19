"""Run as python -m experiments.east_repeat.analyze, from the project root."""
from collections import Counter
from itertools import permutations, product
import json
import math
from pathlib import Path
import random

import numpy as np

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET


FIRST = range(21, 25)
SECOND = range(30, 34)
TRAIN = [*FIRST, *SECOND]
ENE = range(21, 34)
BC = range(63, 74)
ALPHABETS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}


def dist(x, y, n=26):
    return abs((x - y + n // 2) % n - n // 2)


def four_draws(counts):
    """Ordered label draws weighted by the number of distinct item tuples."""
    draws = np.indices((len(counts),) * 4, dtype=np.int16).reshape(4, -1)
    weights = np.ones(draws.shape[1], dtype=np.int64)
    for j, labels in enumerate(draws):
        available = np.asarray(counts)[labels].copy()
        for earlier in draws[:j]:
            available -= labels == earlier
        weights *= available
    assert weights.min() >= 0 and weights.sum() == math.perm(sum(counts), 4)
    return draws, weights


def conditional_draws(fixed):
    counts = Counter(K4_CIPHERTEXT)
    counts.subtract(K4_CIPHERTEXT[i] for i in fixed)
    return four_draws([counts[ch] for ch in STD_ALPHABET])


def tail(weights, mask):
    hits, total = int(weights[mask].sum()), int(weights.sum())
    return {"count": hits, "total": total, "probability": hits / total}


def exact_relabel(alphabet, other, cutoff):
    # Seven distinct original symbols. In order S,R,V,F,G,L,K the
    # four edges are (0,1), (0,2), (3,4), (5,6). Rotate S to rank zero.
    n = len(alphabet)
    edges = [(0, 1), (0, 2), (3, 4), (5, 6)]
    neighbors = {i: sorted((dist(i, j, n), j) for j in range(n) if i != j) for i in range(n)}
    assignments = []

    def extend(prefix, remaining):
        if len(prefix) == 7:
            assignments.append(prefix)
            return
        source = {1: 0, 2: 0, 4: 3, 6: 5}.get(len(prefix))
        candidates = ((0, x) for x in range(n)) if source is None else neighbors[prefix[source]]
        for cost, x in candidates:
            if cost > remaining:
                break
            if x not in prefix:
                extend((*prefix, x), remaining - cost)

    extend((0,), cutoff)
    single = n * len(assignments)
    intersection = 0
    if single:
        a = np.array(assignments, dtype=np.int16)
        ranks = np.array([other.index(ch) for ch in alphabet], dtype=np.int16)
        for offset in range(n):
            mapped = ranks[(a + offset) % n]
            total = sum(dist(mapped[:, i], mapped[:, j], n) for i, j in edges)
            intersection += int((total <= cutoff).sum())
    denom = math.perm(n, 7)
    union = 2 * single - intersection
    return {"total": denom, "single": single, "intersection": intersection, "either": union,
            "prob_single": single / denom, "prob_either": union / denom}


def closeness():
    first, second = [[K4_CIPHERTEXT[i] for i in group] for group in (FIRST, SECOND)]
    draws, weights = conditional_draws(FIRST)
    observed, distances = {}, {}
    for name, alphabet in ALPHABETS.items():
        a, b = [np.array([alphabet.index(c) for c in word]) for word in (first, second)]
        steps = (b - a + 13) % 26 - 13
        observed[name] = {"steps": steps.tolist(), "distance": int(abs(steps).sum())}
        ranks = np.array([alphabet.index(ch) for ch in STD_ALPHABET])
        distances[name] = dist(ranks[draws], a[:, None]).sum(axis=0)
    cut_std = observed["STD"]["distance"]
    cut_min = min(v["distance"] for v in observed.values())
    fixed = {
        "STD": tail(weights, distances["STD"] <= cut_std),
        "either": tail(weights, np.minimum(*distances.values()) <= cut_min),
    }
    # A single injective change of names across all 97 positions preserves
    # all equalities. Only the names present in the eight observations matter.
    labels = list(dict.fromkeys(first + second))
    a, b = [[labels.index(c) for c in word] for word in (first, second)]
    seed, trials, batch = 2026120709, 500_000, 5000
    rng = np.random.default_rng(seed)
    counts = Counter()
    population = np.broadcast_to(np.arange(26, dtype=np.int16), (batch, 26))
    for _ in range(trials // batch):
        assignment = rng.permuted(population, axis=1)[:, :len(labels)]
        totals = {}
        for name, alphabet in ALPHABETS.items():
            ranks = np.array([alphabet.index(c) for c in STD_ALPHABET])[assignment]
            totals[name] = dist(ranks[:, a], ranks[:, b]).sum(axis=1)
        counts["STD"] += int((totals["STD"] <= cut_std).sum())
        counts["either"] += int((np.minimum(*totals.values()) <= cut_min).sum())
    assert first == list("FLRV") and second == list("GKSS")
    return {"observed": observed, "fixed_first": fixed,
            "exact_relabel": exact_relabel(STD_ALPHABET, KRYPTOS_ALPHABET, cut_min),
            "relabel": {"seed": seed, "trials": trials, "counts": dict(counts),
                        "plus_one": {k: (v + 1) / (trials + 1) for k, v in counts.items()}}}


def learned_keys(ct, known, alphabet, sign):
    starts = {}
    for i, j in zip(FIRST, SECOND):
        assert known[i] == known[j]
        start = alphabet.index(ct[i]) - sign * alphabet.index(known[i])
        step = alphabet.index(ct[j]) - alphabet.index(ct[i])
        starts[i % 9] = (i // 9, start, step)
    return {i: (start + (i // 9 - row) * step) % 26
            for i in BC if i % 9 in starts for row, start, step in [starts[i % 9]]}


def prediction():
    ct = K4_CIPHERTEXT
    train = {i: CRIB_CHARS[i] for i in TRAIN}
    rows = {}
    for name, alphabet in ALPHABETS.items():
        for sign in [1, -1]:
            keys = learned_keys(ct, train, alphabet, sign)
            positions = list(keys)
            pred = [sign * (alphabet.index(ct[i]) - keys[i]) % 26 for i in positions]
            truth = np.array([alphabet.index(CRIB_CHARS[i]) for i in positions])
            row = {"positions_1": [i + 1 for i in positions],
                   "predicted": "".join(alphabet[x] for x in pred),
                   "actual": "".join(alphabet[x] for x in truth),
                   "hits": int((pred == truth).sum()), "distance": int(dist(pred, truth).sum())}
            if name == "STD" and sign == 1:
                draws, weights = conditional_draws(ENE)
                candidate = (draws - np.array(list(keys.values()))[:, None]) % 26
                hits = (candidate == truth[:, None]).sum(axis=0)
                distances = dist(candidate, truth[:, None]).sum(axis=0)
                row["hits_upper"] = tail(weights, hits >= row["hits"])
                row["distance_lower"] = tail(weights, distances <= row["distance"])
                row["expected_hits"] = float(weights @ hits / weights.sum())
                row["prob_zero_hits"] = tail(weights, hits == 0)["probability"]
            rows[f"{name}/{sign:+d}"] = row
    return rows


def slow_drift():
    rows = {}
    for name, alphabet in ALPHABETS.items():
        for sign in [1, -1]:
            key = {i: (alphabet.index(K4_CIPHERTEXT[i]) - sign * alphabet.index(p)) % 26
                   for i, p in CRIB_CHARS.items()}
            last, edges = {}, []
            for i in sorted(key):
                col = i % 9
                if col in last:
                    j = last[col]
                    t = (i - j) // 9
                    d = dist(key[i], key[j])
                    edges.append({"positions_1": [j + 1, i + 1], "rows": t,
                                  "distance": d, "min_D": (d + t - 1) // t})
                last[col] = i
            d_train = max(e["min_D"] for e in edges if e["positions_1"][1] <= ENE.stop)
            d_all = max(e["min_D"] for e in edges)
            sizes = [sum(all(dist(x, key[j]) <= d_train * ((i - j) // 9)
                             for j in ENE if j % 9 == i % 9) for x in range(26)) for i in BC]
            rows[f"{name}/{sign:+d}"] = {"train_D": d_train, "joint_D": d_all,
                    "train_only_target_domain_sizes": sizes,
                    "all_edges": edges, "violations_at_train_D": [e for e in edges if e["min_D"] > d_train]}
    return rows


def validate():
    pool = [0, 0, 1, 2, 2, 2]
    sample, weights = four_draws([2, 1, 3])
    actual = Counter({tuple(l): int(w) for l, w in zip(sample.T, weights) if w})
    assert actual == Counter(permutations(pool, 4))
    perm = [2, 5, 7, 4, 1, 3, 0, 6]
    ring = "ABCDEFGH"
    cut = 5
    exact = exact_relabel(ring, "".join(ring[j] for j in perm), cut)
    a = np.array(list(permutations(range(8), 7)))
    b = np.argsort(perm)[a]
    flags = [sum(dist(x[:, i], x[:, j], 8) for i, j in [(0,1),(0,2),(3,4),(5,6)]) <= cut for x in [a,b]]
    assert exact["either"] == np.logical_or(*flags).sum() and exact["single"] == flags[0].sum()
    rng = random.Random(22972)
    fixtures = 0
    for alphabet, sign in product(ALPHABETS.values(), [1, -1]):
        for _ in range(20):
            keys, steps = [[rng.randrange(26) for _ in range(9)] for _ in range(2)]
            pt = [rng.choice(alphabet) for _ in range(97)]
            for i in TRAIN:
                pt[i] = CRIB_CHARS[i]
            ct = []
            for i, p in enumerate(pt):
                col = i % 9
                ct.append(alphabet[(sign * alphabet.index(p) + keys[col]) % 26])
                keys[col] = (keys[col] + steps[col]) % 26
            learned = learned_keys(ct, {i: pt[i] for i in TRAIN}, alphabet, sign)
            assert set(learned) == set(range(66, 70))
            assert all(alphabet[sign * (alphabet.index(ct[i]) - k) % 26] == pt[i] for i, k in learned.items())
            fixtures += 1
    checked = 0
    for n in [5, 6]:
        for start, limit in product(range(n), range(4)):
            reachable = {start}
            for t in range(1, 6):
                reachable = {(x + delta) % n for x in reachable for delta in range(-limit, limit + 1)}
                assert reachable == {y for y in range(n) if dist(start, y, n) <= limit * t}
                checked += 1
    return {"planted_models": fixtures, "small_draw_tuples": math.perm(len(pool), 4),
            "small_relabel_assignments": len(a), "independent_reachability_checks": checked}


if __name__ == "__main__":
    results = {"validation": validate(), "closeness": closeness(),
               "prediction": prediction(), "slow_drift": slow_drift()}
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**results, "slow_drift": {k: {f: x for f, x in v.items() if f != "all_edges"}
                                                for k, v in results["slow_drift"].items()}}, indent=1))
