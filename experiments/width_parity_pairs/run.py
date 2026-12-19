"""H256　偶奇を保存する無作為な二字組全単射と度数保存対照。"""

import gzip
import json
from random import Random
from time import perf_counter

import numpy as np

from experiments.width_markov.constraints import material
from experiments.width_parity_pairs.model import (
    AZ,
    CT,
    HERE,
    PUBLIC,
    SEED,
    TARGETS,
    N,
    U,
    compare,
)

DRAWS = 16384
PRECISE = 65536
SHUFFLES = 99
REPS = 8


def plant(text, start, rng):
    pt = "".join(PUBLIC.get(i, x) for i, x in enumerate(text))
    odd = set(rng.sample(AZ, 13))
    key = {}
    for a in [0, 1]:
        for b in [0, 1]:
            clear = [x + y for x in AZ for y in AZ if int(x in odd) == a and int(y in odd) == b]
            crypt = [
                x + y
                for x in AZ
                for y in AZ
                if (AZ.index(x) + start + 1) % 2 == a and (AZ.index(y) + start + 2) % 2 == b
            ]
            assert len(clear) == len(crypt) == 169
            rng.shuffle(crypt)
            key.update(zip(clear, crypt, strict=True))
    solo = {}
    j = 0 if start else N - 1
    for a in [0, 1]:
        letters = [x for x in AZ if int(x in odd) == a]
        vals = [x for x in AZ if (AZ.index(x) + j + 1) % 2 == a]
        rng.shuffle(vals)
        solo.update(zip(letters, vals, strict=True))
    code = "".join(key[pt[i : i + 2]] for i in range(start, N - 1, 2))
    code = solo[pt[j]] + code if start else code + solo[pt[j]]
    return {
        "plain": pt,
        "odd": "".join(sorted(odd)),
        "start": start,
        "key": "".join(key[x + y] for x in AZ for y in AZ),
        "single": "".join(solo[x] for x in AZ),
        "cipher": code,
    }


def shuffle(code, rng):
    v = list(code)
    for k in range(2):
        group = [i for i in U if AZ.index(code[i]) % 2 == k]
        for i, j in zip(group, rng.sample(group, len(group)), strict=True):
            v[i] = code[j]
    return "".join(v)


def fixtures():
    rng = Random(SEED)
    _, texts = material()
    authors = set()
    samples = []
    for k, x in enumerate(texts):
        if x["pt_author"] in authors:
            continue
        authors.add(x["pt_author"])
        for s in range(2):
            samples.append({"index": k, **plant(x["plaintext_97"], s, rng)})
    assert len(samples) == 48
    return samples


def compare_sides(x):
    if any("ratio" not in item for item in x):
        return None
    left, right = x[0]["ratio"], x[1]["ratio"]
    if left + right == 0:
        return None
    return right / (left + right)


def summary(data, tests):
    full = data[0]["cases"]
    theta = compare_sides(full)
    control = [x["cases"] for x in data if x["kind"] == "negative"]
    valid = [compare_sides(x) for x in control]
    present = [v for v in valid if v is not None]
    high = sum((v - theta) * (theta - 0.5) >= 0 for v in present)
    stat = {
        "observed_second_fraction": theta,
        "valid": len(present),
        "above": high,
        "n": len(valid),
        "upper": 1 - (len(present) - high) / (1 + len(valid)),
    }
    calibration = {}
    for kind in ["synthetic", "mixed"]:
        tab = []
        for start in (0, 1):
            rows = [r for r in data if r["kind"] == kind and tests[r["index"]]["start"] == start]
            ok = [r for r in rows if compare_sides(r["cases"]) is not None]
            correct = sum((compare_sides(r["cases"]) - 0.5) * (start - 0.5) > 0 for r in ok)
            right = {str(i): 0 for i in TARGETS}
            solved = 0
            for row in rows:
                item = row["cases"][start]
                if "marginal" not in item:
                    continue
                solved += 1
                label = tests[row["index"]]["plain"]
                for i in TARGETS:
                    p = item["marginal"][str(i)]
                    right[str(i)] += int(max(p, key=p.get) == label[i - 1])
            tab.append(
                {
                    "n": len(rows),
                    "valid": len(ok),
                    "correct": correct,
                    "classified": solved,
                    "letters": right,
                }
            )
        calibration[kind] = tab
    res = {"actual": full, "shuffle": stat, "calibration": calibration}
    for s in (0, 1):
        v = full[s]["ratio"]
        stat["ratio_tail" + str(s)] = 1 - sum(r[s].get("ratio", float("inf")) < v for r in control) / (
            1 + len(control)
        )
    repeat = [r for r in data if r["kind"] == "precise"]
    if repeat:
        fine = []
        for s in [0, 1]:
            cases = [r["cases"][s] for r in repeat]
            weights = np.array([x["ratio"] for x in cases])
            avg = {
                str(i): {
                    x: float(np.average([a["marginal"][str(i)][x] for a in cases], weights=weights))
                    for x in AZ
                }
                for i in TARGETS
            }
            fine.append(
                {
                    "mean": float(weights.mean()),
                    "stderr": float(weights.std(ddof=1) / np.sqrt(len(weights))),
                    "within": float(np.linalg.norm([a["se"] for a in cases]) / len(weights)),
                    "draws": weights.tolist(),
                    "marginal": avg,
                }
            )
        res["precise"] = fine
    return res


def inputs(samples):
    rng = Random(SEED + 1)
    yield "actual", 0, CT
    for j in range(SHUFFLES):
        yield "negative", j, shuffle(CT, rng)
    for j, item in enumerate(samples):
        yield "synthetic", j, item["cipher"]
        yield "mixed", j, shuffle(item["cipher"], rng)
    for j in range(REPS):
        yield "precise", j, CT


def save(rows, secrets):
    tmp = HERE / "samples.tmp"
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as f:
        f.write(json.dumps({"records": rows, "secrets": secrets}, separators=(",", ":")).encode())
    tmp.replace(HERE / "samples.json.gz")


def main():
    samples = fixtures()
    m, _ = material()
    data = []
    start = perf_counter()
    for k, (kind, index, code) in enumerate(inputs(samples)):
        seed = SEED * 10000 + k * 2
        precision = kind == "precise"
        cases = compare(code, m, seed, PRECISE if precision else DRAWS, precision and index % 2 == 1)
        data.append({"kind": kind, "index": index, "code": code, "seed": seed, "cases": cases})
        if k % 10 == 9 or precision or k == 0:
            save(data, samples)
            print(
                k,
                kind,
                [round(r.get("ratio", -1), 4) for r in cases],
                round(perf_counter() - start),
                flush=True,
            )
    report = summary(data, samples)
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["shuffle"], report["calibration"])


if __name__ == "__main__":
    main()
