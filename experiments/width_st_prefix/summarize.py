"""H270　41と42の組を重み順に集計。"""

import gzip
import json
from collections import Counter
from statistics import median

import numpy as np

from experiments.width_st_prefix.run import AZ, HERE, fixtures


def letters(idx):
    return AZ[idx // 26] + AZ[idx % 26]


def combine(rows):
    mass = [r["mass"] for r in rows]
    p = np.average([r["p"] for r in rows], weights=mass, axis=0)
    drawn = np.average([r["marginal_drawn"] for r in rows], weights=mass, axis=0)
    m = p.reshape(26, 26)
    marg = np.array([m.sum(1), m.sum(0)])
    seq = sorted(range(676), key=lambda j: -p[j])
    return {
        "probabilities": {letters(j): float(p[j]) for j in seq},
        "drawn_error": float(np.max(np.abs(drawn - marg))),
        "marginal": [v.tolist() for v in marg],
        "AN_each": [r["AN"] for r in rows],
        "rank_each": [r["rank"] for r in rows],
        "top_each": [letters(int(np.argmax(r["p"]))) for r in rows],
    }


def analyze(rows, tests):
    observed = rows[0]
    fine = [r for r in rows if r["kind"] == "precise"]
    neg = [r for r in rows if r["kind"] == "negative"]
    valid = [r for r in neg if r["status"] == "ok"]
    above = sum(r["AN"] >= observed["AN"] for r in valid)
    control = {
        "status": dict(Counter(r["status"] for r in neg)),
        "top": dict(Counter(letters(int(np.argmax(r["p"]))) for r in valid)),
        "median": median(r["AN"] for r in valid),
        "above": above,
        "tail": (100 - len(valid) + above) / 100,
    }
    check = {}
    for k in ("synthetic", "mixed"):
        chosen = [r for r in rows if r["kind"] == k]
        for r in chosen:
            target = tests[r["index"]]["plain"][40:42]
            if r["status"] != "ok":
                continue
            p = r["p"]
            x = 26 * AZ.index(target[0]) + AZ.index(target[1])
            check.setdefault(k, {})[str(r["index"])] = [p[x], int(letters(int(np.argmax(p))) == target)]
    common = sorted(set(check["synthetic"]) & set(check["mixed"]))
    paired = {
        "shared": len(common),
        "wins": sum(check["synthetic"][j][0] > check["mixed"][j][0] for j in common),
    }
    for k, values in check.items():
        paired[k] = {"complete": len(values), "hits": sum(v[1] for v in values.values())}
    return {
        "primary": combine([observed]),
        "precise": combine(fine),
        "control": control,
        "paired": paired,
        "individual": check,
    }


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == 156
    answer = analyze(rows, fixtures())
    (HERE / "results.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf8")
    for k in ("primary", "precise"):
        v = answer[k]
        print(list(v["probabilities"].items())[:9], v["drawn_error"], v["rank_each"], v["top_each"])
    print(answer["control"], answer["paired"])


if __name__ == "__main__":
    main()
