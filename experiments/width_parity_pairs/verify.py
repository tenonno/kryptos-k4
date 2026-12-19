"""H256　均等分布での閉じた計算と小さい全列挙、事後に重複を棄却する抽出。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from math import perm, prod

import numpy as np

from experiments.width_parity_pairs.model import (
    Joint,
    Sample,
    compare,
    symbols,
)
from experiments.width_parity_pairs.run import (
    AZ,
    CT,
    HERE,
    PUBLIC,
    SEED,
    N,
    U,
    material,
    summary,
)
from k4.data import check_cribs


def check_keys(secret):
    for t in secret:
        plain = t["plain"]
        assert check_cribs(plain) == (24, 24)
        odd = t["odd"]
        assert len(set(odd)) == 13
        table = t["key"]
        s = t["start"]
        forward = {}
        for i, x in enumerate(AZ):
            for j, y in enumerate(AZ):
                k = 2 * (i * 26 + j)
                a, b = table[k : k + 2]
                assert ((s + 1 + AZ.index(a)) % 2) == int(x in odd)
                assert ((s + 2 + AZ.index(b)) % 2) == int(y in odd)
                forward[x, y] = a + b
        assert len(set(forward.values())) == 676 and "".join(sorted(t["single"])) == AZ
        single = 0 if s else N - 1
        assert all(
            (x in odd) == bool((single + 1 + AZ.index(z)) & 1)
            for x, z in zip(AZ, t["single"], strict=True)
        )
        result = [""] * N
        result[single] = t["single"][AZ.index(plain[single])]
        for i in range(s, N - 1, 2):
            result[i : i + 2] = forward[plain[i], plain[i + 1]]
        assert "".join(result) == t["cipher"]


def uniform(code, s):
    # ある分割の内部で点検する。公開文字は常に同じ群に属し、他の記号は改名できる。
    eng = Joint(code, np.full((27, 26), 1 / 26))
    bits = eng.parts[0]
    fixed = defaultdict(dict)
    for i in range(s, N - 1, 2):
        y = code[i : i + 2]
        a = fixed[y]
        for j in (i, i + 1):
            if j in PUBLIC:
                assert a.setdefault(j - i, PUBLIC[j]) == PUBLIC[j]
    spaces = defaultdict(list)
    for y, a in fixed.items():
        k = tuple((AZ.index(x) + s + i + 1) % 2 for i, x in enumerate(y))
        picks = [
            x + z
            for x in AZ
            for z in AZ
            if (bits[AZ.index(x)], bits[AZ.index(z)]) == k
            and all((x, z)[ix] == v for ix, v in a.items())
        ]
        spaces[k].append(picks)
    probability = 1.0
    for pool in spaces.values():
        small = [r for r in pool if len(r) < 169]
        ways = sum(len(set(z)) == len(z) for z in product(*small))
        probability *= ways / prod(map(len, small))
        probability *= perm(169 - len(small), len(pool) - len(small)) / 169 ** (len(pool) - len(small))
    d = sum(2 - len(r) for r in fixed.values()) + 1
    return probability * 13 ** (d - len(U)) * 169**48 / prod(perm(169, len(v)) for v in spaces.values())


def brute(test, model):
    # 1つの分割、離れた2個の二字組以外は全て固定して 13^4 通りを直接合計。
    c = test["cipher"]
    s = test["start"]
    eng = Joint(c, model)
    eng.parts = np.array([[int(x in test["odd"]) for x in AZ]])
    eng.domain.cache_clear()
    lab, pairs, counts, fixed, _a = symbols(c, s)
    initial = {lab[i]: test["plain"][i] for i in range(N)}
    free = [i for i, j in pairs if i not in fixed and j not in fixed]
    first, last = free[0], free[-1]
    active = [first, first + 1, last, last + 1]
    pins = {k: x for k, x in initial.items() if k not in active}
    allowed = [pins.get(lab[i], AZ) for i in range(N)]
    sampler = Sample(eng, (lab, pairs, counts, pins, allowed))
    exact = eng.compute(lab, allowed)
    assert sampler.n == 4
    weights = np.ones(13**4)
    options = [[j for j, b in enumerate(eng.parts[0]) if b == eng.q[i]] for i in active]
    selected = np.array(list(product(*options)))
    characters = {i: selected[:, j] for j, i in enumerate(active)}
    for k, x in pins.items():
        characters[k] = AZ.index(x)
    for i in U:
        prev = characters[lab[i - 1]] if i - 1 in U else -1
        weights *= model[prev, characters[lab[i]]] * 26
    assert abs(weights.mean() / exact["score"] - 1) < 1e-10
    blocked = {AZ.index(pins[i]) * 26 + AZ.index(pins[j]) for i, j in pairs if i in pins and j in pins}
    code1 = selected[:, 0] * 26 + selected[:, 1]
    code2 = selected[:, 2] * 26 + selected[:, 3]
    good = (code1 != code2) & ~np.isin(code1, list(blocked)) & ~np.isin(code2, list(blocked))
    expected = weights[good].sum() / weights.sum()
    m, _, _, _ = sampler.estimate(exact["per_part"], np.random.default_rng(SEED), 32768)
    assert abs(expected - m) < 0.012
    return [float(expected), float(m)]


def cross():
    model, _ = material()
    flat = np.full((27, 26), 1 / 26)
    a = compare(CT, flat, SEED + 21, 32768)
    b = compare(CT, flat, SEED + 30, 32768, True, False)
    closed = []
    for s in [0, 1]:
        v = uniform(CT, s)
        for r in (a[s], b[s]):
            assert abs(v - r["ratio"]) < 6 * r["se"] + 1e-9
        closed.append([v, a[s]["ratio"], b[s]["ratio"]])
    trials = compare(CT, model, SEED + 100, 131072, False, False)
    return closed, trials


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        data = json.load(f)
    rows = data["records"]
    tests = data["secrets"]
    check_keys(tests)
    doc = json.loads((HERE / "results.json").read_text())
    assert doc == summary(rows, tests)
    for r in rows:
        code = r["code"]
        c = CT if r["kind"] in ["actual", "negative", "precise"] else tests[r["index"]]["cipher"]
        assert Counter(code) == Counter(c)
        assert all(x == code[i] for i, x in enumerate(c) if i in PUBLIC)
        assert all((AZ.index(x) - AZ.index(y)) % 2 == 0 for x, y in zip(c, code, strict=True))
        for v in r["cases"]:
            if v["status"] == "ok":
                assert all(abs(sum(p.values()) - 1) < 1e-10 for p in v["marginal"].values())
    m, _ = material()
    small = [brute(t, m) for t in tests[:2]]
    flat, ind = cross()
    check = []
    for s, v in enumerate(doc["precise"]):
        r = ind[s]
        error = abs(v["mean"] - r["ratio"])
        assert error < 6 * (r["se"] ** 2 + v["stderr"] ** 2) ** 0.5
        check.append([v["mean"], r["ratio"], r["se"], r["ess"]])
    out = {
        "trials": len(rows),
        "encrypted": len(tests),
        "direct_small": small,
        "uniform": flat,
        "rejection": check,
    }
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
