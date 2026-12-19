"""H266 同じ種類数の組で条件をそろえ、両方式の確率を比較する。"""

import json
from math import sqrt
from statistics import stdev

from experiments.width_both_counts.run import (
    AZ,
    CT,
    HERE,
    SIZE,
    code_id,
    load,
    save,
    sources,
    target,
)
from experiments.width_repeat_count.run import H256, PAIRS, POS, SLOTS
from experiments.width_repeat_count.summary import (
    FOLLOW,
    THRESHOLD,
    controls,
    prediction,
    theta,
)


def summarize_counts(rows, code):
    """同じ種の試行を二重に含めない。両開始の共通の平文による共分散も数える。"""
    x, y = divmod(target(code), SIZE)
    n = sum(row["n"] for row in rows)
    counts = [sum(row["matrices"][j][x][y] for row in rows) for j in range(4)]
    profiles = []
    for side in range(2):
        hist = [r["letters"][side][str(target(code))] for r in rows]
        letters = [
            [sum(v) for v in zip(*positions, strict=True)] for positions in zip(*hist, strict=True)
        ]
        assert all(sum(a) == counts[side] for a in letters)
        profiles.append(letters)
    return (x, y), n, counts, profiles


def compare(rows, record):
    ds, n, counts, profiles = summarize_counts(rows, record["code"])
    a, b, c, h = counts
    sides = []
    for side in range(2):
        m = counts[side]
        f = record["cases"][side].get("ratio")
        leaders = None
        if m:
            leaders = "".join(AZ[v.index(max(v))] for v in profiles[side])
        likelihood = m / c if m and c else None
        sides.append(
            {
                "n": m,
                "p": m / n,
                "unstable": m < THRESHOLD,
                "count": likelihood,
                "full": f,
                "rest": f / likelihood if likelihood and f is not None else None,
                "leaders": leaders,
                "letters": profiles[side],
            }
        )
    # 方式同士の直接比較では基準の標本数cが相殺される。0件を棄却としない。
    choice = {"count": None, "full": theta(sides, "full"), "rest": None}
    if a and b:
        choice["count"] = b / (a + b)
        conditional = [{"value": z["full"] / z["n"] if z["full"] is not None else None} for z in sides]
        choice["rest"] = theta(conditional, "value")
    return {
        "kind": record["kind"],
        "index": record["index"],
        "D": ds,
        "n": n,
        "base": c,
        "both": h,
        "sides": sides,
        "theta": choice,
    }


def common_marginals(rows):
    """同じ側の種類数を両仮説に与え、後から反対側の種類数を与えた場合の分解。"""
    x, y = divmod(target(CT), SIZE)
    n = sum(row["n"] for row in rows)
    tables = []
    for j in range(3):
        tab = [r["matrices"][j] for r in rows]
        p = sum(sum(v[x]) for v in tab) / n
        q = sum(sum(line[y] for line in v) for v in tab) / n
        joint = sum(v[x][y] for v in tab) / n
        tables.append({"D1": p, "D2": q, "joint": joint, "dependence": joint / (p * q)})
    ratio = {k: tables[1][k] / tables[0][k] for k in tables[0]}
    ratio["D2_given_D1"] = ratio["joint"] / ratio["D1"]
    ratio["D1_given_D2"] = ratio["joint"] / ratio["D2"]
    info = {"start_1_start_2_base": tables, "ratios": ratio}
    if len(rows) > 1:
        batch = [common_marginals([row])["ratios"] for row in rows]
        info["se_from_batches"] = {k: stdev([v[k] for v in batch]) / sqrt(len(rows)) for k in ratio}
    return info


def precise(rows):
    ds, n, counts, profiles = summarize_counts(rows, CT)
    a, b, c, h = counts
    old = load("results.json")["actual"]
    reference = load(H256 / "results.json")["precise"]
    null = load("samples.json.gz")["groups"][code_id(CT)]["null"]
    sides = []
    for s in range(2):
        d, m = ds[s], counts[s]
        matrices = [row["matrices"][s] for row in rows]
        aligned = sum(sum(v[d]) if not s else sum(t[d] for t in v) for v in matrices)
        p_null = null[s]["ways"][d] / SLOTS**PAIRS
        own = (aligned / n) / p_null
        double = m / c
        relative = sqrt(1 / m + 1 / c - 2 / n)
        f = reference[s]["mean"]
        rest = f / double
        positions = {}
        for j, i in enumerate(POS):
            profile = {x: k / m for x, k in zip(AZ, profiles[s][j], strict=True)}
            info = prediction(profile, FOLLOW[j])
            second = sorted(profile.values(), reverse=True)[1]
            delta = info["peak"] - second
            p = info["prob"]
            info.update(
                se_goal=sqrt(p * (1 - p) / m),
                gap=delta,
                se_gap=sqrt((info["peak"] + second - delta**2) / m),
            )
            positions[str(i)] = {**old["sides"][s]["positions"][str(i)], "double": info}
        sides.append(
            {
                "D": d,
                "hits": m,
                "p": m / n,
                "se_p": sqrt((m / n) * (1 - m / n) / n),
                "aligned_hits": aligned,
                "aligned_p": aligned / n,
                "aligned_base": p_null,
                "aligned_lr": own,
                "opposite_given_aligned": m / aligned,
                "base_opposite_given_aligned": (c / n) / p_null,
                "opposite_increment": double / own,
                "double": double,
                "se_double": relative * double,
                "rest": rest,
                "se_rest": rest * sqrt(relative**2 + (reference[s]["stderr"] / f) ** 2),
                "full": f,
                "positions": positions,
            }
        )
    ratio = {
        k: sides[1][k] / sides[0][k]
        for k in ("aligned_lr", "opposite_increment", "double", "rest", "full")
    }
    r = sqrt(1 / a + 1 / b - 2 * h / (a * b))
    # 逆側の観測を加えた後と前の倍率の比。対数にして個々の標本への偏微分を合計。
    u, v = [side["aligned_hits"] for side in sides]
    j, k, l = [sum(row["matrices"][t][ds[0]][ds[1]] for row in rows) for t in (4, 5, 6)]
    own = sqrt(1 / u + 1 / v - 2 * j / (u * v))
    covariance = h / (a * b) - k / (a * v) - l / (b * u) + j / (u * v)
    relative = sqrt(1 / a - 1 / u + 1 / b - 1 / v - 2 * covariance)
    full_rel = old["ratios"]["se_full"] / old["ratios"]["full"]
    ratio.update(
        se_double=ratio["double"] * r,
        se_rest=ratio["rest"] * sqrt(r * r + full_rel**2),
        se_full=ratio["full"] * full_rel,
        h264_count=old["ratios"]["count"],
        se_opposite_increment=ratio["opposite_increment"] * relative,
        se_aligned_lr=ratio["aligned_lr"] * own,
    )
    return {
        "D": ds,
        "n": n,
        "base": c,
        "p_base": c / n,
        "both": h,
        "sides": sides,
        "ratios": ratio,
        "common_marginals": common_marginals(rows),
    }


def summarize(bank):
    records, secrets = sources()
    compared = [compare([bank["groups"][code_id(v["code"])]], v) for v in records]
    trials = [bank["groups"][code_id(CT)], *bank["additional"]]
    actual = precise(trials)
    tests = controls(compared, records, secrets)
    for group in ("negative", "synthetic", "mixed"):
        subset = [v for v in compared if v["kind"] == group]
        tests["uncertainty"][group].append(
            {
                "base_zeros": sum(x["base"] == 0 for x in subset),
                "incomplete": sum(x["theta"]["count"] is None for x in subset),
                "unstable": sum(min(y["n"] for y in x["sides"]) < THRESHOLD for x in subset),
            }
        )
    neg = [v for v in compared if v["kind"] == "negative"]
    stable = [v for v in neg if not any(y["unstable"] for y in v["sides"])]
    limit = compared[0]["theta"]["count"]
    tests["stable_only"]["negative"] = {
        "n": len(stable),
        "at_least": sum(v["theta"]["count"] >= limit for v in stable),
    }
    tests["negative_matching_D"] = sum(v["D"] == compared[0]["D"] for v in neg)
    tests["negative_distinct_D"] = len({v["D"] for v in neg})
    return {
        "samples": compared[0]["n"],
        "groups": len(bank["groups"]),
        "threshold": THRESHOLD,
        "main": compared[0],
        "actual": actual,
        "controls": tests,
    }, compared


if __name__ == "__main__":
    results, comparisons = summarize(load(HERE / "samples.json.gz"))
    save("comparisons.json.gz", comparisons)
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
    print(results["actual"]["ratios"])
    print(results["controls"])
