"""H259　元の二字組で採点した対照と、刻字から再構成した対照を比較する。"""

from collections import Counter
from itertools import product
from statistics import mean, median

import numpy as np

from experiments.width_markov.constraints import AZ, U
from experiments.width_sampler.run import COUNT
from experiments.width_twenty.setup import load, save

PAIRS = ["".join(v) for v in product(AZ, repeat=2)]
POSITIONS = (36, 40, 41, 43, 44, 45, 46, 47, 78, 93)
CONDITIONS = ("shuffle", "matched", "within", "locked")


def winners(r):
    def pick(v, letters):
        return letters[v.index(max(v))]

    out = {str(i): pick(r["marginals"][U.index(i - 1)], AZ) for i in POSITIONS}
    out["pair"] = pick(r["pairs"], PAIRS)
    return out


def win(pos, neg):
    if pos["status"] != "ok":
        return False
    return neg["status"] == "impossible" or (neg["status"] == "ok" and pos["logZ"] > neg["logZ"])


def negatives(observed, draws):
    valid = [d for d in draws if d["status"] == "ok"]
    scores = [r["logZ"] for r in valid]
    first = observed[0]
    # H251は元の41に付いた変数を記録する。採点順で41番目に移った変数も別掲する。
    displayed = [d["marginals"][U.index(d["order"][40] - 1)] for d in valid]
    return {
        "n": len(draws),
        "status": dict(Counter(r["status"] for r in draws)),
        "higher": len(draws) - sum(win(first, r) for r in draws),
        "tail": [(1 + len(draws) - sum(win(t, r) for r in draws)) / (1 + len(draws)) for t in observed],
        "scores": scores,
        "median": median(scores) if scores else None,
        "distances": [r["distance"] for r in valid if "distance" in r],
        "A_higher": sum(r["A"] >= first["A"] for r in valid),
        "A_median": median(r["A"] for r in valid) if valid else None,
        "index_41": {
            "moved": sum(r["order"][40] != 41 for r in valid),
            "first_A": sum(v[0] == max(v) for v in displayed),
            "A_higher": sum(v[0] >= first["A"] for v in displayed),
            "A_median": median(v[0] for v in displayed) if valid else None,
        },
        "leaders": {key: dict(Counter(winners(r)[key] for r in valid)) for key in winners(first)},
    }


def synthetic(records, contrasts, secrets):
    indices = {s["index"]: s for s in records}
    comparisons = []
    for row in contrasts:
        idx = row["index"]
        text = secrets[idx]["plain"]
        source = indices[idx]
        comparisons.append(
            {
                "index": idx,
                "status": row["status"],
                "win": win(source, row),
                "fixed": source.get("fixed"),
                "right": source.get("best41") == text[40],
                "negative_right": row.get("best41") == text[40],
                "pair_right": source["status"] == "ok" and winners(source)["pair"] == text[44:46],
                "negative_pair_right": row["status"] == "ok" and winners(row)["pair"] == text[44:46],
            }
        )
    return {
        "n": len(comparisons),
        "rows": comparisons,
        "totals": {
            k: sum(r[k] for r in comparisons)
            for k in ("win", "fixed", "right", "negative_right", "pair_right", "negative_pair_right")
        },
        "free_right": sum(r["right"] and not r["fixed"] for r in comparisons),
        "free_negative_right": sum(r["negative_right"] and not r["fixed"] for r in comparisons),
    }


def effects(sets):
    left, right = sets["within"], sets["matched"]
    paired = list(zip(left, right, strict=True))
    assert all(a["seed"] == b["seed"] for a, b in paired)
    ok = [(a, b) for a, b in paired if a["status"] == b["status"] == "ok"]
    diff = [a["logZ"] - b["logZ"] for a, b in ok]
    return {
        "differences": diff,
        "mean": mean(diff) if diff else None,
        "median": median(diff) if diff else None,
        "order_only_higher": sum(d > 0 for d in diff),
        "same_leaders": {
            key: sum(winners(a)[key] == winners(b)[key] for a, b in ok) for key in winners(left[0])
        },
    }


def summary(all_rows, single, controls):
    actual = [r for r in all_rows if r["kind"] == "actual"]
    samples = [r for r in all_rows if r["kind"] == "synthetic"]
    counts = dict(Counter(r["status"] for r in all_rows))
    marg = np.mean([r["marginals"] for r in actual], axis=0)
    pairs = np.mean([r["pairs"] for r in actual], axis=0) / COUNT
    relaxed = [r for r in all_rows if r["kind"] == "relaxed"]
    exact = np.array([[single["actual"]["marginal"][str(i + 1)][x] for x in AZ] for i in U])
    difference = np.mean([r["marginals"] for r in relaxed], axis=0) - exact
    result = {
        "status": counts,
        "forced_rows": actual[0]["rows"],
        "logZ": [r["logZ"] for r in actual],
        "A": [r["A"] for r in actual],
        "exchange_min": min(min(r["exchange"]) for r in actual),
        "coarse_gap": max(abs(r["logZ"] - r["coarse"]) for r in actual),
        "marginal": {
            str(i + 1): dict(zip(AZ, z.tolist(), strict=True)) for i, z in zip(U, marg, strict=True)
        },
        "pair45": {
            PAIRS[i]: float(pairs[i])
            for i in sorted(range(676), key=lambda i: -pairs[i])
            if pairs[i] > 0 or PAIRS[i] in ("IN", "HA")
        },
        "relaxed": {
            "true": float(np.log(single["actual"]["score"])),
            "logZ": [r["logZ"] for r in relaxed],
            "A": [r["A"] for r in relaxed],
            "max_error": float(abs(difference).max()),
            "mean_tv": float(abs(difference).sum(axis=1).mean() / 2),
        },
    }
    for name, hide in [("actual_controls", False), ("synthetic_controls", True)]:
        sets = {
            k: [r for r in all_rows if r["kind"] == k and (r["index"] is not None) == hide]
            for k in CONDITIONS
        }
        values = {
            k: synthetic(samples, draws, controls) if hide else negatives(actual, draws)
            for k, draws in sets.items()
        }
        result[name] = values | {"paired": effects(sets)}
    return result


if __name__ == "__main__":
    trials = load("samples.json.gz") + load("locked.json.gz")
    single = load("single_scores.json")
    keys = load("controls.json.gz")["distinct"]
    out = summary(trials, single, keys)
    save("results.json", out)
    print(out["status"], out["logZ"], out["A"], out["relaxed"])
    for key in CONDITIONS:
        print(key, out["actual_controls"][key]["tail"], out["synthetic_controls"][key]["totals"])
