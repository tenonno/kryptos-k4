"""H273　予測は反対文字の全除外で、未固定は異なる2例で点検する。"""

import gzip
import json
from collections import Counter

from experiments.width_double_grid.audit import Audit, admits, reencrypt
from experiments.width_that_remote.run import (
    AZ,
    BRANCH,
    HERE,
    SIDES,
    SOURCE,
    report,
    setup,
)
from k4.data import CRIB_CHARS as PUBLIC


def main():
    with gzip.open(HERE / "examples.json.gz", "rt") as f:
        raw = json.load(f)
    with gzip.open(SOURCE / "examples.json.gz", "rt") as f:
        source = json.load(f)["data"]
    planted, secret = source["plant9"]
    reencrypt(planted, secret["used"], 9, PUBLIC)
    assert raw["inputs"] == {k: v[0] for k, v in source.items()}
    audit = {k: Audit(v, 9) for k, v in raw["inputs"].items()}
    count = Counter()
    rows = raw["rows"]
    seen = set()
    for item in rows:
        kind, g, s, t = (item[k] for k in ["kind", "stage", "side", "tag"])
        mode = "pa_" + s
        pins, targets = setup(g, t)
        assert g != "front" or all(j < 47 for j in pins)
        seen.add((kind, g, s, t))
        if item["status"] == "no":
            audit[kind].reject(mode, pins)
            count["excluded"] += 1
            continue
        count["possible"] += 1
        for witness in item["proofs"]:
            reencrypt(raw["inputs"][kind], witness, 9, pins)
            assert admits(witness, mode)
            count["examples"] += 1
        predicted = {}
        for j in targets:
            options = {key["pt"][j] for key in item["proofs"]}
            if len(options) == 1:
                correct = next(iter(options))
                predicted[str(j + 1)] = correct
                for x in AZ:
                    if x != correct:
                        audit[kind].reject(mode, pins | {j: x})
                        count["alternatives"] += 1
                count["fixed"] += 1
            else:
                count["open"] += 1
        assert predicted == item["fixed"]
    assert len(rows) == len(seen) == len(source) * 2 * len(BRANCH) * len(SIDES)
    out = report(rows)
    assert out == json.loads((HERE / "results.json").read_text())
    for label in ("real", "plant9", "shuffle_real", "shuffle_plant9"):
        matrix = out[label]["front"]
        for values in matrix.values():
            for r in values.values():
                if r:
                    assert r["correct"] == [
                        str(i + 1) for i, x in sorted(PUBLIC.items()) if r["fixed"].get(str(i + 1)) == x
                    ]
    (HERE / "verification.json").write_text(json.dumps(count, indent=2) + "\n", encoding="utf8")
    print(count)
    for label, tab in out.items():
        scores = [r for side in tab["front"].values() for r in side.values() if r]
        print(
            label,
            len(scores),
            sum(len(r["correct"]) for r in scores),
            sum(len(r["fixed"]) for r in scores),
        )


if __name__ == "__main__":
    main()
