"""H269　分母と分子を別々に足し、条件付きの確率を集計する。"""

import gzip
import json
from statistics import mean, median

from experiments.width_four_joint.run import HERE, SOURCES


def record(rows):
    ref = rows[0]["baseline"]
    suffix = rows[0]["suffix"]
    sides = [(s,) for s in range(2)] + [(0, 1)]
    scores = []
    for ids in sides:
        items = [r["cases"][s] for r in rows for s in ids]
        if not all("den" in a and "value" in a for a in items) or not sum(a["den"] for a in items):
            scores.append(None)
        else:
            scores.append(sum(v["value"] for v in items) / sum(v["den"] for v in items))
    return {
        "p": scores,
        "baseline": ref,
        "suffix": suffix,
        "given_suffix": ref / suffix if suffix else None,
    }


def stats(rows, mode):
    part = [r for r in rows if r["mode"] == mode]
    out = {}
    for word in ("ANST", "ANDT"):
        sub = [r for r in part if r["word"] == word]
        main = record([r for r in sub if r["kind"] == "actual"])
        fine = [r for r in sub if r["kind"] == "precise"]
        detail = record(fine)
        assert len(fine) == 8
        detail["repeats"] = [record([r])["p"] for r in fine]
        detail["gain"] = [v / detail["baseline"] for v in detail["p"]]
        if word == "ANST":
            detail["first_given_ST"] = detail["p"][0] / detail["given_suffix"]
        out[word] = {"primary": main, "precise": detail}
    negatives = [record([r])["p"] for r in part if r["kind"] == "negative"]
    assert len(negatives) == 99
    table = []
    for s in range(3):
        values = [v[s] for v in negatives if v[s] is not None]
        high = sum(x >= out["ANST"]["primary"]["p"][s] for x in values)
        table.append(
            {
                "n": len(values),
                "at_least": high,
                "median": median(values),
                "positive": sum(v > 0 for v in values),
                "conservative": (100 - len(values) + high) / 100,
            }
        )
    out["negative"] = table
    with gzip.open(SOURCES[mode] / "samples.json.gz", "rt") as f:
        tests = json.load(f)["secrets"]
    calibration = []
    for s in range(2):
        samples = [i for i, t in enumerate(tests) if t["start"] == s]

        def select(kind, s=s, samples=samples):
            return {
                r["index"]: record([r])["p"][s]
                for r in part
                if r["kind"] == kind and r["index"] in samples
            }

        x, y = select("synthetic"), select("mixed")
        matched = [i for i in samples if x[i] is not None and y[i] is not None]
        ready = [v for v in x.values() if v is not None]
        calibration.append(
            {
                "n": len(samples),
                "trained": len(ready),
                "paired": len(matched),
                "wins": sum(x[i] > y[i] for i in matched),
                "over_one": sum(v > 1 for v in ready),
                "mean": mean(ready),
                "median": median(ready),
            }
        )
    out["calibration"] = calibration
    return out


def summary(rows):
    assert len(rows) == 426
    return {mode: stats(rows, mode) for mode in SOURCES}


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    report = summary(rows)
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for name, q in report.items():
        print(name)
        for word in ("ANST", "ANDT"):
            print(word, {a: b for a, b in q[word]["precise"].items() if a != "repeats"})
        print(q["negative"], q["calibration"])


if __name__ == "__main__":
    main()
