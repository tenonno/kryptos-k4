"""H276　最大値を取る操作は対照でも繰り返す。"""

from collections import Counter
from itertools import pairwise
from math import isfinite
from statistics import median

import numpy as np

from experiments.width_clock_remote.experiment import (
    AZ,
    CT,
    HYP,
    KINDS,
    LIVE,
    MODES,
    NEG,
    REPS,
    models,
    prepare,
    read_gz,
    write_json,
)


def propagated(code):
    forced = {}
    for name, (roots, fixed, _, _) in prepare(code).items():
        forced[name] = {i + 1: fixed[r] for i, r in enumerate(roots) if LIVE[i] == "1" and r in fixed}
    return forced


def describe_forced(data, actual):
    # 順位を見た後の記述。既に採点した対照に、どの固定位置が残ったか。
    patterns = {
        "base": [40, 41, 42, 43, 44],
        "NDA": [18, 19],
        "X": [19],
        "AND A": [13, 46, 78, 94],
        "I FOUND A": [13, 46, 78, 94],
    }
    out = {}
    for kind in KINDS:
        neg = [
            propagated(r["code"]) for r in data["cases"] if r["group"] == "real" and r["kind"] == kind
        ]
        out[kind] = {
            h: sum(all(a[h].get(i) == actual[h][i] for i in idx) for a in neg)
            for h, idx in patterns.items()
        }
    word = [AZ.index(actual["base"][i]) for i in patterns["base"]]
    out["internal_log_factor"] = {
        mode: float(sum(np.log(lm[x, y]) for x, y in pairwise(word)))
        for mode, lm in zip(MODES, models(), strict=True)
    }
    return out


def score(row, mode, rep):
    def amount(name, model):
        samples = row["samples"][name][model]
        values = [z[0] if z is not None else -np.inf for z in samples]
        if rep is not None:
            return values[rep]
        return float(np.logaddexp.reduce(values) - np.log(REPS))

    s = {h: amount(h, mode) - amount(h, "uniform") for h in HYP}
    assert all(isfinite(x) for x in s.values())
    first = max(HYP[1:], key=s.get)
    return s | {"max": s[first], "gain": s[first] - s["base"], "winner": first}


def trial(data, mode, rep):
    cases = data["cases"]
    rows = {row["id"]: score(row, mode, rep) for row in cases}
    result = rows["real_000"]
    test = {"real": result}
    truth = data["plants"]
    positives = [rows[f"plant{i:02}_000"] for i in range(len(truth))]
    test["true_targets"] = {
        q: dict(Counter(z["winner"] for z, u in zip(positives, truth, strict=True) if u["target"] == q))
        for q in ("AND A", "I FOUND A", "X")
    }
    test["correct"] = sum(z["winner"] == u["target"] for z, u in zip(positives, truth, strict=True))
    for j, kind in enumerate(KINDS):
        shuffles = [rows[r["id"]] for r in cases if r["group"] == "real" and r["kind"] == kind]
        assert len(shuffles) == NEG
        controls = [rows[f"plant{i:02}_{j + 1:03}"] for i in range(len(truth))]
        test[kind] = {
            "ranks": {
                name: 1 + sum(row[name] >= result[name] for row in shuffles)
                for name in (*HYP, "max", "gain")
            },
            "median": {name: median(r[name] for r in shuffles) for name in (*HYP, "max", "gain")},
            "winners": dict(Counter(r["winner"] for r in shuffles)),
            "plant_wins": {
                name: sum(p[name] > c[name] for p, c in zip(positives, controls, strict=True))
                for name in ("base", "max", "gain")
            },
            "plant_true_above_shuffle": sum(
                p[u["target"]] > c[u["target"]]
                for u, p, c in zip(truth, positives, controls, strict=True)
            ),
            "plant_median_delta": {
                name: median(p[name] - c[name] for p, c in zip(positives, controls, strict=True))
                for name in ("base", "max", "gain")
            },
        }
    return test, rows


def main():
    d = read_gz("samples.json.gz")
    s = {}
    table = {}
    for mode in MODES[1:]:
        s[mode], table[mode] = trial(d, mode, None)
        s[mode]["replicates"] = [trial(d, mode, rep)[0] for rep in range(REPS)]
        z = s[mode]
        print(
            mode,
            {k: round(v, 3) if isinstance(v, float) else v for k, v in z["real"].items()},
            z["correct"],
        )
        for kind in KINDS:
            print(kind, z[kind]["ranks"], z[kind]["plant_wins"])
    k = s["K2"]
    proceed = all(
        k[kind]["plant_wins"]["max"] >= 13 and all(k[kind]["ranks"][v] <= 5 for v in ("max", "gain"))
        for kind in KINDS
    )
    changes = {}
    for kind in KINDS:
        samples = [r for r in d["cases"] if r["group"] == "real" and r["kind"] == kind]
        moved = [r["moved"] for r in samples]
        changes[kind] = {
            "range": [min(moved), max(moved)],
            "median": median(moved),
            "trials": samples[-1]["draw"],
            "free": samples[0]["moveable"],
        }
    forced = propagated(CT)
    reps = [trial(d, "K2", i)[1] for i in range(REPS)]
    diff = {v: abs(reps[0][v]["max"] - reps[1][v]["max"]) for v in reps[0]}
    stability = {
        "median_max_diff": median(diff.values()),
        "real_max_diff": diff["real_000"],
        "winner_equal": sum(reps[0][v]["winner"] == reps[1][v]["winner"] for v in reps[0]),
    }
    write_json(
        "results.json",
        {
            "continue": proceed,
            "n_neg": NEG,
            "particles": d["particles"],
            "reps": REPS,
            "forced": forced,
            "posthoc": describe_forced(d, forced),
            "changed": changes,
            "stability": stability,
            "scores": s,
        },
    )
    write_json("scores.json", table)
    print("継続", proceed, changes, stability)


if __name__ == "__main__":
    main()
