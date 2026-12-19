"""H264　種類数と残りの条件付き倍率、位置別の重みと対照を集計する。"""

from math import sqrt
from statistics import stdev

from experiments.width_markov.run import Chain
from experiments.width_repeat_count.run import (
    AZ,
    CT,
    H256,
    PAIRS,
    POS,
    SLOTS,
    code_id,
    load,
    material,
    observed,
    save,
    sources,
)
from k4.data import CRIB_CHARS as PUBLIC

METHODS = ("count", "rest", "full")
FOLLOW = "ANST"
THRESHOLD = 400
SPOTS = range(1, len(CT) + 1)


def side_info(group, side, k, n, full):
    counts = group["letters"][side][k]
    m = sum(counts[0])
    assert all(sum(x) == m for x in counts)
    p0 = group["null"][side]["ways"][k] / (SLOTS**PAIRS)
    p1 = m / n
    info = {
        "D": k,
        "p0": p0,
        "p1": p1,
        "n": m,
        "unstable": m < THRESHOLD,
        "status_full": full["status"],
        "full": full.get("ratio"),
        "se_full": full.get("se"),
        "count": None,
        "rest": None,
        "leaders": None,
    }
    if m:
        r = p1 / p0
        info.update(
            count=r,
            rest=None if "ratio" not in full else full["ratio"] / r,
            leaders="".join(AZ[v.index(max(v))] for v in counts),
            se_count=sqrt(p1 * (1 - p1) / n) / p0,
        )
    return info


def theta(pair, name):
    a, b = (side[name] for side in pair)
    if a is None or b is None or a + b == 0:
        return None
    return b / (a + b)


def one(group, n, row):
    k = [observed(row["code"], s) for s in (0, 1)]
    sides = [side_info(group, s, k[s], n, row["cases"][s]) for s in (0, 1)]
    return {
        "kind": row["kind"],
        "index": row["index"],
        "tag": code_id(row["code"]),
        "sides": sides,
        "theta": {name: theta(sides, name) for name in METHODS},
    }


def tail(observed, values):
    ok = [v for v in values if v is not None]
    at_least = sum((v - observed) * (observed - 0.5) >= 0 for v in ok)
    return {
        "actual": observed,
        "valid": len(ok),
        "extreme": at_least,
        "ties": sum(v == observed for v in ok),
        "upper": (1 + at_least + len(values) - len(ok)) / (len(values) + 1),
    }


def controls(cases, records, secrets):
    original = cases[0]
    neg = [x for x in cases if x["kind"] == "negative"]
    assert len(neg) == 99
    out = {key: tail(original["theta"][key], [x["theta"][key] for x in neg]) for key in METHODS}
    for s in (0, 1):
        for method in METHODS:
            key = f"{s + 1}_{method}"
            reference = original["sides"][s][method]
            values = [x["sides"][s][method] for x in neg]
            valid = [v for v in values if v is not None]
            out[key] = {
                "actual": reference,
                "higher": sum(v >= reference for v in valid),
                "ties": sum(v == reference for v in valid),
                "valid": len(valid),
            }
    for kind in ("synthetic", "mixed"):
        by_start = []
        for s in (0, 1):
            subset = [
                (r, c, secrets[r["index"]]["plain"])
                for r, c in zip(records, cases, strict=True)
                if r["kind"] == kind and secrets[r["index"]]["start"] == s
            ]
            tab = {"n": len(subset)}
            for method in METHODS:
                values = [c["theta"][method] for _, c, _ in subset if c["theta"][method] is not None]
                tab[method] = {
                    "valid": len(values),
                    "correct": sum((v - 0.5) * (s - 0.5) > 0 for v in values),
                    "ties": values.count(0.5),
                }
            for method in ("count", "full"):
                choices = []
                for r, c, pt in subset:
                    if method == "count":
                        guess = c["sides"][s]["leaders"]
                    elif "marginal" in r["cases"][s]:
                        p = r["cases"][s]["marginal"]
                        guess = "".join(max(p[str(i)], key=p[str(i)].get) for i in POS)
                    else:
                        guess = None
                    if guess:
                        choices.append([guess[j] == pt[i - 1] for j, i in enumerate(POS)])
                tab[method].update(
                    classified=len(choices), hits=[sum(z[j] for z in choices) for j in range(4)]
                )
            by_start.append(tab)
        out[kind] = by_start
    out["uncertainty"] = {
        kind: [
            {
                "unstable": sum(x["sides"][s]["unstable"] for x in cases if x["kind"] == kind),
                "minimum": min(x["sides"][s]["n"] for x in cases if x["kind"] == kind),
            }
            for s in (0, 1)
        ]
        for kind in ("actual", "negative", "synthetic", "mixed")
    }
    out["stable_only"] = {}
    for kind in ("synthetic", "mixed"):
        kept = [c for c in cases if c["kind"] == kind and not any(w["unstable"] for w in c["sides"])]
        out["stable_only"][kind] = {
            "n": len(kept),
            "correct": {
                method: sum(
                    c["theta"][method] is not None
                    and (c["theta"][method] - 0.5) * (secrets[c["index"]]["start"] - 0.5) > 0
                    for c in kept
                )
                for method in METHODS
            },
        }
    return out


def prediction(distribution, goal):
    letter = max(distribution, key=distribution.get)
    return {
        "best": letter,
        "peak": distribution[letter],
        "target": goal,
        "prob": distribution[goal],
        "rank": 1 + sum(p > distribution[goal] for p in distribution.values()),
        "distribution": distribution,
    }


def actual(main, group, n, reference):
    model, _ = material()
    chain = Chain(model, CT)
    _, baseline = chain.score([AZ] * len(CT), True)
    indices = [i for i in SPOTS if i - 1 not in PUBLIC]
    prior = {i: dict(zip(AZ, baseline[indices.index(i)].tolist(), strict=True)) for i in POS}
    chain.masks.cache_clear()
    out = []
    for s in (0, 1):
        source = reference["precise"][s]
        r = main["sides"][s].copy()
        count = r["count"]
        r.update(full=source["mean"], se_full=source["stderr"], rest=source["mean"] / count)
        r["se_rest"] = r["rest"] * sqrt((r["se_full"] / r["full"]) ** 2 + (r["se_count"] / count) ** 2)
        d = r["D"]
        r["null_sizes"] = group["null"][s]["sizes"]
        p0 = [v / SLOTS**PAIRS for v in group["null"][s]["ways"]]
        p1 = [sum(v[0]) / n for v in group["letters"][s]]
        for lab, probs in (("null", p0), ("english", p1)):
            r[lab] = {
                "dist": probs,
                "expected": sum(i * p for i, p in enumerate(probs)),
                "mode": probs.index(max(probs)),
            }
        positions = {}
        for j, i in enumerate(POS):
            z = group["letters"][s][d][j]
            p = {x: a / r["n"] for x, a in zip(AZ, z, strict=True)}
            goal = FOLLOW[j]
            info = prediction(p, goal)
            q = info["prob"]
            second = sorted(p.values(), reverse=True)[1]
            delta = info["peak"] - second
            info.update(
                se_goal=sqrt(q * (1 - q) / r["n"]),
                gap=delta,
                se_gap=sqrt((info["peak"] + second - delta**2) / r["n"]),
            )
            positions[str(i)] = {
                "prior": prediction(prior[i], goal),
                "count": info,
                "full": prediction(source["marginal"][str(i)], goal),
            }
        r["positions"] = positions
        out.append(r)
    ratios = {k: out[1][k] / out[0][k] for k in METHODS}
    hits = group["joint"][out[0]["D"]][out[1]["D"]]
    m0, m1 = (r["n"] for r in out)
    relative_count = sqrt(1 / m0 + 1 / m1 - 2 * hits / (m0 * m1))
    a, b = reference["precise"]
    differences = [y / b["mean"] - x / a["mean"] for x, y in zip(a["draws"], b["draws"], strict=True)]
    relative_full = stdev(differences) / sqrt(len(differences))
    ratios.update(
        se_count=ratios["count"] * relative_count,
        se_full=ratios["full"] * relative_full,
        se_rest=ratios["rest"] * sqrt(relative_count**2 + relative_full**2),
        joint_hits=hits,
    )
    matched = {}
    for k in sorted({s["D"] for s in out}):
        left, right = [r["english"]["dist"][k] / r["null"]["dist"][k] for r in out]
        matched[str(k)] = {"first": left, "second": right, "ratio": right / left}
    return {"sides": out, "ratios": ratios, "same_D": matched}


def summarize(data):
    records, secrets = sources()
    n = data["samples"]
    cases = [one(data["groups"][code_id(r["code"])], n, r) for r in records]
    report = {
        "samples": n,
        "groups": len(data["groups"]),
        "threshold": THRESHOLD,
        "actual": actual(cases[0], data["groups"][code_id(CT)], n, load(H256 / "results.json")),
        "main": cases[0],
        "controls": controls(cases, records, secrets),
    }
    return report, cases


if __name__ == "__main__":
    report, cases = summarize(load("samples.json.gz"))
    save("comparisons.json.gz", cases)
    save("results.json", report)
    print(report["actual"]["ratios"])
    print(report["controls"])
