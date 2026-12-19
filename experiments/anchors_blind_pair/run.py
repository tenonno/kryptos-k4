"""H222　次の刻字対を伏せて、同じ履歴から未知の3文字と次の2文字を評価。"""

import json
from random import Random

from experiments.anchors_blind_pair.marginal import (
    AZ,
    CT,
    HERE,
    LETTER,
    MATCH,
    NAMES,
    PAIR,
    PINS,
    SEED,
    TRIPLE,
    encode,
    np,
    solver,
)
from experiments.anchors_our_plan.language import spell
from experiments.anchors_prose.run import plant
from experiments.anchors_replication.restore import GROUPS
from experiments.anchors_replication.verify import reconstruct

CODE = [AZ.index(x) for x in CT]
KEYS = {"35": 1, "37-39": 3, "39": 1, "43": 1, "44": 1, "43-44": 2}
TARGET = {"37-39": TRIPLE, "39": LETTER, "43-44": PAIR, "43": AZ.index("S"), "44": AZ.index("T")}
EMPTY = [i for i in range(len(CODE)) if i not in PINS]


def shuffle(code, rng, keep=False):
    ct = code.copy()
    for b in range(1 + keep):
        idx = [i for i in EMPTY if not keep or code[i] % 2 == b]
        for i, j in zip(idx, rng.sample(idx, len(idx)), strict=True):
            ct[i] = code[j]
    assert sorted(ct) == sorted(code)
    return ct


def summary(row):
    out = {k: row[k] for k in ("p_st", "urp_st")}
    for key, n in KEYS.items():
        w = row[key]
        winners = np.argsort(-w, kind="stable")
        leaders = {spell(int(i), n): float(w[i]) for i in winners[:10]}
        out[key] = {"leaders": leaders}
        if key in TARGET:
            index = TARGET[key]
            out[key].update({"mass": float(w[index]), "rank": 1 + int((w > w[index] + 1e-14).sum())})
    return out


def compare(predict, actual, rng, keep):
    output = {}
    sample = {m: [] for m in NAMES}
    for _ in range(999):
        for name, row in predict(shuffle(CODE, rng, keep)).items():
            if row is not None:
                sample[name].append([float(row[k][x]) for k, x in TARGET.items()])
    for name, values in sample.items():
        a = np.asarray(values)
        above = [int(np.sum(a[:, i] >= actual[name][k]["mass"] - 1e-14)) for i, k in enumerate(TARGET)]
        output[name] = {
            "n": len(values),
            "above": dict(zip(TARGET, above, strict=True)),
            "medians": dict(zip(TARGET, np.median(a, axis=0).tolist(), strict=True)),
        }
    return output


def control(predict, code, text):
    target = {"39": encode(text[38]), "37-39": encode(text[36:39]), "43-44": encode(text[42:44])}
    scores = {}
    for name, row in predict(code).items():
        if row is None:
            scores[name] = None
        else:
            scores[name] = {
                k: [int(np.argmax(row[k]) == x), float(row[k][x])] for k, x in target.items()
            }
    return scores


def benchmark(predict, rng):
    meta = json.loads((HERE.parent / "anchors_replication/results.json").read_text())
    texts = reconstruct(meta)
    ids = [
        i
        for g in GROUPS
        for i in rng.sample([j for j, t in enumerate(meta["positions"]) if t[0] == g], 128)
    ]
    trials = {}
    for k, style in enumerate(("small", "all")):
        groups = {"natural": [], "shuffle": []}
        for i in ids:
            pt = texts[i]
            ct = plant(pt, k, SEED + 10000 * k + i)
            assert all(CODE[a] == ct[a] for a in MATCH)
            groups["natural"].append(control(predict, ct, pt))
            groups["shuffle"].append(control(predict, shuffle(ct, rng), pt))
        results = {}
        for variant, scores in groups.items():
            summary_v = {}
            for name in NAMES:
                completed = [s[name] for s in scores if s[name] is not None]
                measures = {}
                for key in ("39", "37-39", "43-44"):
                    vals = [s[key] for s in completed]
                    measures[key] = {
                        "correct": sum(x for x, _ in vals),
                        "mean": sum(p for _, p in vals) / len(vals),
                    }
                summary_v[name] = {"n": len(completed), "metrics": measures}
            results[variant] = summary_v
        print(style, results["natural"][style], results["shuffle"][style], flush=True)
        trials[style] = results
    return ids, trials


def main():
    rng = Random(SEED)
    predict = solver()
    actual = {name: summary(row) for name, row in predict(CODE).items()}
    for name, row in actual.items():
        print(
            name, [(k, list(row[k]["leaders"].items())[:1], row[k]["rank"]) for k in TARGET], flush=True
        )
    null = compare(predict, actual, rng, False)
    fixed = compare(predict, actual, rng, True)
    print("shuffled", null["all"], fixed["all"], flush=True)
    ids, tests = benchmark(predict, rng)
    record = {
        "seed": SEED,
        "actual": actual,
        "null": null,
        "same_parity": fixed,
        "windows": ids,
        "controls": tests,
    }
    (HERE / "results.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
