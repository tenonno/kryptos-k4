"""H207　未知73位置を全て用い、公開マスへの一致の集まりを調べる。"""

import json
from math import comb
from pathlib import Path

from experiments.anchors_influence.run import SEED as PREV
from experiments.anchors_influence.run import corpus
from experiments.anchors_prose.run import plant
from experiments.anchors_unseen.run import CODE, NAMES, PINS, N, np
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 20736
EMPTY = [i for i in range(N) if i not in PINS]
FOCUS = ("progress9", "fixed16")


def patterns():
    out = {}
    for fixed in [False, True]:
        for w in range(2 if fixed else 1, 49, 2 if fixed else 1):
            name = ("fixed" if fixed else "progress") + str(w)
            targets = {}
            for j in range(w):
                pins = [(i, x) for i, x in PINS.items() if i % w == j]
                steps = [0] if fixed else range(w % 2, 26, 2)
                choices = []
                for d in steps:
                    pairs = {(x, (CODE[i] - d * (i // w)) % 26) for i, x in pins}
                    if len({x for x, y in pairs}) == len(pairs) == len({y for x, y in pairs}):
                        choices.append((d, dict(pairs)))
                if not choices:
                    break
                if len(choices) == 1 and pins:
                    d, base = choices[0]
                    for i in range(j, N, w):
                        if i not in PINS:
                            targets[i] = {(y + d * (i // w)) % 26: AZ[x] for x, y in base.items()}
            else:
                out[name] = dict(sorted(targets.items()))
    return out


def ranges(n):
    tab = np.ones((n + 1, n + 1))
    for h in range(2, n + 1):
        count = 0
        for s in range(h, n + 1):
            count += (n - s + 1) * comb(s - 2, h - 2)
            tab[h, s] = count / comb(n, h)
        assert count == comb(n, h)
    return tab


def calculate(data, domain):
    n = len(domain)
    if n == 0:
        return (np.zeros(len(data), dtype=int), np.zeros(len(data), dtype=int), np.ones(len(data)))
    table = np.zeros((n, 26), dtype=bool)
    for j, values in enumerate(domain.values()):
        table[j, list(values)] = True
    hits = table[np.arange(n), data[:, list(domain)]]
    counts = hits.sum(axis=1)
    span = n - np.argmax(hits, axis=1) - np.argmax(hits[:, ::-1], axis=1)
    span[counts == 0] = 0
    return counts, span, ranges(n)[counts, span]


def sample(rows, rng):
    # 各位置の刻字番号の偶奇を保持し、同じ偶奇内で値を並べ替える。
    out = rows.copy()
    for bit in (0, 1):
        ids = rows[:, EMPTY] % 2 == bit
        row, col = np.nonzero(ids)
        keys = np.where(ids, rng.random(ids.shape), 2.0)
        seq = keys.argsort(axis=1)
        ranks = (ids.cumsum(axis=1) - 1)[row, col]
        source = seq[row, ranks]
        choices = np.array(EMPTY)
        out[row, choices[col]] = rows[row, choices[source]]
    return out


def benchmark(data, all_models, ref=None):
    stored = {}
    best = np.ones(len(data))
    for name, domain in all_models.items():
        h, s, stat = calculate(data, domain)
        best = np.minimum(best, stat)
        if ref is not None and name not in FOCUS:
            continue
        if ref is None:
            n = len(domain)
            row = {
                "n": n,
                "eligible": [i + 1 for i in domain],
                "hits": int(h[0]),
                "span": int(s[0]),
                "score": float(stat[0]),
                "predicted": {
                    i + 1: values[CODE[i]] for i, values in domain.items() if CODE[i] in values
                },
            }
            key = row
        else:
            key = ref["models"][name]
            row = {}
        equal = h == key["hits"]
        low = stat <= key["score"] + 1e-15
        row.update(
            as_low=int(low.sum()),
            equal_hits=int(equal.sum()),
            equal_and_low=int((equal & low).sum()),
            at_least_hits=int((h >= key["hits"]).sum()),
            histogram=np.bincount(h).tolist(),
        )
        stored[name] = row
    cutoff = ref["best"] if ref else best[0]
    return {
        "n": len(data),
        "models": stored,
        "best": float(cutoff),
        "best_as_low": int((best <= cutoff + 1e-15).sum()),
        "best_values": np.quantile(best, [0.001, 0.01, 0.05, 0.5]).tolist(),
    }


def main():
    models = patterns()
    rng = np.random.default_rng(SEED)
    null = np.repeat(np.array([CODE], dtype=np.uint8), 100000, axis=0)
    for start in range(1, len(null), 5000):
        null[start : start + 5000] = sample(null[start : start + 5000], rng)
    real = benchmark(null, models)
    real["winners"] = [name for name, d in real["models"].items() if d["score"] == real["best"]]
    print(len(models), real["winners"], real["best"], real["best_as_low"], flush=True)
    for name in FOCUS:
        print(name, real["models"][name], flush=True)
    sources = list(corpus())
    pos = {}
    for k, label in enumerate(NAMES):
        all_ct = np.array(
            [plant(text, k, PREV + 100000 * k + t * 3 + 1) for t, (_, _, text) in enumerate(sources)],
            dtype=np.uint8,
        )
        natural = benchmark(all_ct, models, real)
        negative = benchmark(sample(all_ct, rng), models, real)
        pos[label] = {"natural": natural, "negative": negative}
        print(label, natural["best_as_low"], negative["best_as_low"], flush=True)
    out = {"seed": SEED, "actual": real, "controls": pos}
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
