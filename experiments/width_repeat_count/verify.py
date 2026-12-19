"""H264　包除原理、別の連鎖計算、独立標本および合成の秘密鍵で照合。"""

from collections import Counter
from functools import cache
from math import comb

import numpy as np

from experiments.width_markov.run import Chain
from experiments.width_parity_pairs.model import FULL, Joint, Sample
from experiments.width_parity_pairs.verify import check_keys
from experiments.width_repeat_count.run import (
    AZ,
    CT,
    H256,
    PAIRS,
    POS,
    PUBLIC,
    SEED,
    SLOTS,
    N,
    code_id,
    load,
    material,
    save,
    sources,
)
from experiments.width_repeat_count.summary import METHODS, summarize

U = [j for j in range(N) if j not in PUBLIC]
IND = 131072


@cache
def inclusion(n):
    # 使用した箱を選び、1個以上未使用の箱が残る場合を包除する。
    return [
        comb(SLOTS, d) * sum((-1) ** (d - j) * comb(d, j) * j**n for j in range(d + 1))
        for d in range(n + 1)
    ]


def result_null(code, s):
    bits = [AZ.index(x) % 2 for x in code]
    hist = Counter(zip(bits[s : s + 2 * PAIRS : 2], bits[s + 1 : s + 1 + 2 * PAIRS : 2], strict=True))
    counts = [hist[i, j] for i in range(2) for j in range(2)]
    values = np.array([1], dtype=object)
    for n in counts:
        values = np.convolve(values, np.array(inclusion(n), dtype=object))
    assert sum(values) == SLOTS**PAIRS
    return {"sizes": counts, "ways": values.tolist()}


def occupancy(seq, s):
    pair = 26 * seq[:, s : s + 2 * PAIRS : 2] + seq[:, s + 1 : s + 1 + 2 * PAIRS : 2]
    return 1 + np.count_nonzero(np.diff(np.sort(pair, axis=1), axis=1), axis=1)


def cross_sample(model, reference, n):
    # H256の二字組の等号と重複排除を外し、連鎖の消去順を逆に辿る。
    eng = Joint(CT, model)
    spec = (FULL, [], Counter(), PUBLIC, [PUBLIC.get(i, AZ) for i in FULL])
    sampler = Sample(eng, spec, True, targets=range(1, N + 1))
    exact = eng.compute(FULL, spec[-1])
    prob = exact["per_part"]
    rng = np.random.default_rng(SEED + 1000)
    chosen = rng.choice(len(prob), size=IND, p=prob / prob.sum())
    hist = np.zeros((PAIRS + 1, PAIRS + 1), dtype=np.int64)
    used, counts = np.unique(chosen, return_counts=True)
    for j in range(0, len(used), 128):
        ids = used[j : j + 128]
        traces = np.repeat(np.arange(len(ids)), counts[j : j + 128])
        z, cache = sampler.messages(ids)
        assert np.allclose(z, prob[ids], rtol=1e-10, atol=0)
        for t in range(0, len(traces), 4096):
            w, text = sampler.draw(ids, traces[t : t + 4096], cache, rng)
            assert np.max(abs(w - 1)) < 1e-10
            assert all(np.all(text[:, i] == AZ.index(x)) for i, x in PUBLIC.items())
            np.add.at(hist, (occupancy(text, 0), occupancy(text, 1)), 1)
    assert hist.sum() == IND
    peak = 0.0
    result = []
    for axis in [1, 0, None]:
        a, b = (
            np.array(reference).sum(axis) if axis is not None else np.ravel(reference),
            hist.sum(axis) if axis is not None else hist.ravel(),
        )
        total = a + b
        z = total / (n + IND)
        enough = total >= 50
        gaps = abs(a / n - b / IND)
        t = gaps[enough] / np.sqrt(z[enough] * (1 - z[enough]) * (1 / n + 1 / IND))
        peak = max(peak, float(t.max()))
        result.append(float(gaps.sum() / 2))
    eng.domain.cache_clear()
    assert peak < 7
    return {
        "independent_n": IND,
        "max_z": peak,
        "tv_first_second_joint": result,
        "first": hist.sum(1).tolist(),
        "second": hist.sum(0).tolist(),
    }


def validate_group(code, g, n, model):
    q = [(i + AZ.index(x)) % 2 for i, x in enumerate(code, 1)]
    assert g["q"] == q and sum(g["draws"]) == n
    joint = np.array(g["joint"])
    freq = np.array(g["letters"])
    assert joint.shape == (49, 49) and joint.min() >= 0 and joint.sum() == n
    assert freq.shape == (2, 49, 4, 26) and freq.min() >= 0
    for s in [0, 1]:
        assert result_null(code, s) == g["null"][s]
        assert np.all(freq[s].sum(2) == joint.sum(1 - s)[:, None])
    assert np.array_equal(freq[0].sum(0), freq[1].sum(0))
    chain = Chain(model, code)
    ref, marg = chain.score([AZ] * N, True)
    err = abs(np.mean(g["weights"]) / ref - 1)
    chain.masks.cache_clear()
    check = Joint(code, model)
    details = check.compute(FULL, [AZ] * N)["per_part"]
    err = max(err, np.max(abs(details / g["weights"] - 1)))
    check.domain.cache_clear()
    assert err < 1e-10
    p = marg[[U.index(i - 1) for i in POS]]
    observed = freq[0].sum(0)
    assert (observed[p == 0] == 0).all()
    subset = p * n >= 50
    z = np.abs(observed - n * p)[subset] / np.sqrt(n * p * (1 - p))[subset]
    assert z.max() < 7
    return float(err), float(z.max())


def direct_summary(record, cases):
    for method in METHODS:
        actual = cases[0]["sides"]
        values = []
        counts = Counter()
        al, ar = (r[method] for r in actual)
        for case in cases:
            l, r = (row[method] for row in case["sides"])
            assert l is not None and r is not None and l + r > 0
            if case["kind"] == "negative":
                values.append((ar - al) * (r * al - l * ar) >= 0)
            if case["kind"] in ("synthetic", "mixed"):
                side = case["index"] % 2
                counts[case["kind"], side] += int((r - l) * (side - 0.5) > 0)
        assert sum(values) == record["controls"][method]["extreme"]
        for kind in ["synthetic", "mixed"]:
            for s in (0, 1):
                assert counts[kind, s] == record["controls"][kind][s][method]["correct"]
    actual = record["actual"]["ratios"]
    assert abs(actual["rest"] * actual["count"] / actual["full"] - 1) < 1e-13


def main():
    records, keys = sources()
    check_keys(keys)
    assert all(e["start"] == j % 2 for j, e in enumerate(keys))
    for e in keys:
        s = e["start"]
        plain = [e["plain"][i : i + 2] for i in range(s, N - 1, 2)]
        coded = [e["cipher"][i : i + 2] for i in range(s, N - 1, 2)]
        assert len(set(plain)) == len(set(coded)) == len(set(zip(plain, coded, strict=True)))
    data = load("samples.json.gz")
    report = load("results.json")
    cases = load("comparisons.json.gz")
    n = data["samples"]
    assert summarize(data) == (report, cases)
    assert len(cases) == 196 and data["seed"] == SEED
    seen = {}
    for rec, item in zip(records, cases, strict=True):
        src = CT if rec["kind"] in ("actual", "negative") else keys[rec["index"]]["cipher"]
        code = rec["code"]
        assert Counter(src) == Counter(code)
        assert all(
            x == y if i in PUBLIC else (AZ.index(x) - AZ.index(y)) % 2 == 0
            for i, (x, y) in enumerate(zip(code, src, strict=True))
        )
        tag = item["tag"]
        assert tag == code_id(src)
        seen.setdefault(tag, code)
        g = data["groups"][tag]
        arr = np.array(g["joint"])
        for s, side in enumerate(item["sides"]):
            value = len(set(zip(code[s : s + 96 : 2], code[s + 1 : s + 97 : 2], strict=True)))
            assert value == side["D"]
            x = int(arr.sum(1 - s)[value])
            assert x == side["n"] and x > 0
            ratio = (x * SLOTS**PAIRS) / (n * g["null"][s]["ways"][value])
            assert abs(ratio / side["count"] - 1) < 1e-14
            full = rec["cases"][s]["ratio"]
            assert abs(side["rest"] * ratio - full) < 1e-12 * max(1.0, full)
    assert seen.keys() == data["groups"].keys()
    direct_summary(report, cases)
    previous = load(H256 / "results.json")
    assert report["controls"]["full"]["extreme"] == previous["shuffle"]["above"]
    model, _ = material()
    peak = error = 0.0
    for tag, code in seen.items():
        err, z = validate_group(code, data["groups"][tag], n, model)
        error, peak = max(error, err), max(peak, z)
    out = {
        "inputs": len(records),
        "positive_keys": len(keys),
        "groups": len(seen),
        "null_distributions": 2 * len(seen),
        "normalization_error": error,
        "single_max_z": peak,
        "independent": cross_sample(model, data["groups"][code_id(CT)]["joint"], n),
    }
    save("verification.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
