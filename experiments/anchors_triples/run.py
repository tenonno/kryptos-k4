"""H217　37〜39字を候補のままにして、離れた53位置から鍵の重みを集計する。"""

import json
from functools import lru_cache
from pathlib import Path
from random import Random

from experiments.anchors_prose.run import SEED as PREV
from experiments.anchors_prose.run import plant, samples
from experiments.anchors_unseen.run import CODE, FREQ, MAIN, ROWS, draw, np, plan, score
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 21737
FOCUS = (36, 37, 38)
WORDS = ("URP", "MYP", "MEP", "ENG", "BEH", "BER", "REH", "RER")


@lru_cache(65536)
def availability(bit, x):
    return ROWS[:, x] == bit


def cell(code, bits, col, target, x):
    indices, excluded, choices = col
    q = bits[target]
    if not np.any(availability(q, x)):
        return 0.0
    total = np.zeros(len(ROWS))
    for d, reverse in choices:
        y = (code[target] - d * (target // 9)) % 26
        if (y in reverse and reverse[y] != x) or (y not in reverse and x in reverse.values()):
            continue
        known = reverse
        missing = list(excluded)
        scale = 1.0
        if y not in reverse:
            scale /= 13 - len(excluded[q])
            known = reverse | {y: x}
            missing[q] = tuple(sorted((*missing[q], x)))
        groups = ({}, {})
        for i in indices:
            z = (code[i] - (i // 9) * d) % 26
            if z in known:
                scale *= FREQ[known[z]]
            else:
                c = groups[bits[i]]
                c[z] = c.get(z, 0) + 1
        for b in (0, 1):
            scale = scale * draw(b, missing[b], tuple(sorted(groups[b].values(), reverse=True)))
        total += scale
    return total * availability(q, x) / len(choices)


def evaluate(code, k, keep, words, details=False):
    bits = [(c + i + 1) % 2 for i, c in enumerate(code)]
    cols = plan(k, keep)
    factors = []
    score(code, cols, 1.0, bits, factors)
    combined = np.prod(factors, axis=0)
    weights = combined / combined.sum()
    pieces = []
    marginal = []
    for h, i in enumerate(FOCUS):
        j = i % 9
        use = AZ if details else {w[h] for w in words}
        items = {x: cell(code, bits, cols[j], i, AZ.index(x)) / factors[j] for x in use}
        if details:
            assert np.max(abs(sum(items.values()) - 1)) < 1e-10
            marginal.append({x: float(weights @ items[x]) for x in AZ})
        pieces.append(items)
    probs = {}
    for w in words:
        density = np.prod([pcs[x] for pcs, x in zip(pieces, w, strict=True)], axis=0)
        probs[w] = float(weights @ density)
    return {"marginal": marginal, "probability": probs}


def shuffle(code, rng):
    out = code.copy()
    for q in (0, 1):
        loc = [i for i in MAIN if code[i] % 2 == q]
        for i, j in zip(loc, rng.sample(loc, len(loc)), strict=True):
            out[i] = code[j]
    return out


def main():
    rng = Random(SEED)
    records = {}
    corpus = list(samples())[:1024]
    for k, style in enumerate(("small", "full")):
        base = evaluate(CODE, k, [], WORDS, True)
        actual = evaluate(CODE, k, MAIN, WORDS, True)
        p = actual["probability"]["URP"]
        print(style, base["probability"], actual["probability"], flush=True)
        null = [
            evaluate(shuffle(CODE, rng), k, MAIN, ("URP",))["probability"]["URP"] for _ in range(999)
        ]
        rank = min(
            1,
            2 * min(1 + sum(t <= p + 1e-14 for t in null), 1 + sum(t >= p - 1e-14 for t in null)) / 1000,
        )
        controls = []
        for n, (_, _, txt) in enumerate(corpus):
            if n % 128 >= 32:
                continue
            code = plant(txt, k, PREV + 100000 * k + n * 3 + 1)
            word = txt[36:39]
            a, b, c = [
                evaluate(ct, k, keep, [word])["probability"][word]
                for ct, keep in [(code, []), (code, MAIN), (shuffle(code, rng), MAIN)]
            ]
            assert min(a, b, c) > 0
            controls.append([a, b, c])
        print(style, rank, len(controls), sum(b > c + 1e-14 for a, b, c in controls), flush=True)
        records[style] = {
            "base": base,
            "actual": actual,
            "null": null,
            "two_sided": rank,
            "controls": controls,
        }
    (HERE / "results.json").write_text(
        json.dumps({"seed": SEED, "modes": records}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
