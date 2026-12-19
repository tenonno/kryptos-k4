"""H262　固定した外側ごとに使用可能な全刻字対を直接列挙する検算。"""

import gzip
import json
from itertools import product

import numpy as np

from experiments.width_bridge.model import (
    AZ,
    HERE,
    HIDE,
    SEED,
    Missing,
    Window,
    examine,
    symbols,
)
from experiments.width_bridge.run import inputs
from experiments.width_parity_pairs.run import CT, fixtures, material
from experiments.width_parity_pairs.verify import check_keys


def enumerate_words(case, model):
    # 完全な外側の平文と、見えている刻字対との対応だけを参照する。
    s = case["start"]
    plain = case["plain"]
    c = case["cipher"]
    odd = set(case["odd"])
    engine = Missing(c, model, HIDE)
    engine.parts = np.array([[int(x in odd) for x in AZ]])
    engine.domain.cache_clear()
    w = Window(engine, symbols(engine.code, s, HIDE), s, False)
    args = [np.array([AZ.index(x)]) for x in plain]
    obs = w.inner(np.ones(1), args, np.zeros(1, int))
    mapping = {}
    for i in range(s, len(c) - 1, 2):
        if not ({i, i + 1} & set(HIDE)):
            key = plain[i : i + 2]
            assert mapping.setdefault(key, c[i : i + 2]) == c[i : i + 2]
    current = set(mapping.values())

    def compatible(key, u):
        return all(
            (x in odd) == ((AZ.index(y) + k + s + 1) % 2)
            for k, (x, y) in enumerate(zip(key, u, strict=True))
        )

    choices = {}
    for key in [plain[39] + a for a in AZ] + [b + plain[44] for b in AZ]:
        if key in mapping:
            choices[key] = [mapping[key]]
        else:
            choices[key] = [
                a + b
                for a, b in product(AZ, repeat=2)
                if a + b not in current and compatible(key, a + b)
            ]
    # 4文字を完全に展開したマルコフ確率。実装の3乗、5乗は使わない。
    l, r = AZ.index(plain[39]), AZ.index(plain[44])
    t = model[:26]
    raw = (
        t[l, :, None, None, None]
        * t[:, :, None, None]
        * t[None, :, :, None]
        * t[None, None, :, :]
        * t[None, None, None, :, r]
    )
    raw /= raw.sum()
    edge = raw.sum(axis=(1, 2))
    if not s:
        err = float(np.max(abs(edge - w.kernel)))
        assert err < 1e-11 and abs(obs[0] - 1) < 1e-11
        return {"start": s, "error": err}
    assigned = np.zeros((26, 26))
    repeats = np.zeros((2, 26))
    cipher = np.zeros((2, 26))
    collo = 0
    for a, b in product(range(26), repeat=2):
        u = plain[39] + AZ[a]
        v = AZ[b] + plain[44]
        first = choices[u]
        second = choices[v]
        for y in first:
            if y[0] != c[39]:
                continue
            n = 1 if u == v else len(second) - (y in second)
            for z in second:
                if z[1] != c[44] or (u == v) != (y == z):
                    continue
                weight = 169 * edge[a, b] / (len(first) * n)
                assigned[a, b] += weight
                cipher[0, AZ.index(y[1])] += weight
                cipher[1, AZ.index(z[0])] += weight
                if u in mapping:
                    repeats[0, a] += weight
                if v in mapping:
                    repeats[1, b] += weight
                if u == v and u not in mapping:
                    collo += weight
    errors = [abs(obs[0] - assigned.sum()), abs(collo - w.cross_total)]
    errors.extend(
        np.max(abs(a - b))
        for a, b in [(w.kernel, assigned), (w.cipher, cipher), (w.repeat_mass, repeats)]
    )
    exact = raw * (assigned / edge)[:, None, None, :] / assigned.sum()
    reply = w.summary()
    for pos in range(4):
        axis = tuple(a for a in range(4) if a != pos)
        errors.append(np.max(abs(exact.sum(axis) - reply[str(pos + 41)])))
    for word in ("ANST", "ANDT", "ASST"):
        errors.append(abs(reply["groups"][word][0] - exact[tuple(AZ.index(x) for x in word)]))
    assert max(errors) < 1e-10
    return {"start": s, "error": float(max(errors)), "same_new": float(collo)}


def basic():
    keys = fixtures()
    check_keys(keys)
    lm, _ = material()
    changed = "".join(AZ[(AZ.index(c) + 13) % 26] if i in HIDE else c for i, c in enumerate(CT))
    for s in (0, 1):
        assert examine(CT, lm, s, 1024, SEED) == examine(changed, lm, s, 1024, SEED)
    small = [enumerate_words(keys[i], lm) for i in [0, 1, 3, 5, 7, 9, 11, 13, 15, 17]]
    return {"masked": True, "secrets": len(keys), "direct": small}


def main():
    from experiments.width_bridge.summarize import analyze

    out = basic()
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == 204
    for r, plan in zip(rows, inputs(), strict=True):
        assert (r["kind"], r["index"], r["code"]) == plan
        assert all(r["code"][j] == "-" for j in HIDE)
        for s, result in enumerate(r["cases"]):
            if result["status"] != "ok":
                continue
            ends = np.array(result["ends"])
            for key in ["41", "42", "43", "44"]:
                val = result[key]
                assert abs(sum(val) - 1) < 1e-10 and min(val) > -1e-12
            assert np.max(abs(ends.sum(1) - result["41"])) < 1e-10
            assert np.max(abs(ends.sum(0) - result["44"])) < 1e-10
            if s:
                for side, j in enumerate(["41", "44"]):
                    assert abs(sum(result["cipher"][side]) - 1) < 1e-10
                    assert max(np.array(result["reuse"][side]) - result[j]) < 1e-10
    assert analyze(rows) == json.loads((HERE / "results.json").read_text())
    out["records"] = len(rows)
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
