"""H273　前半を与えた段階で決まる後半と、両語を与えた遠隔の予測。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.width_double_grid.core import AZ, FRONT, HELD, Engine, N, Rule
from experiments.width_that.run import HERE as SOURCE

HERE = Path(__file__).resolve().parent
SEED = 27347
BRANCH = ["base", "THAT", "THAN", "OURPLANSTHAT", "OURPLANSTHAN"]
SIDES = ["first", "second", "joint"]


def setup(stage, tag):
    known = FRONT.copy()
    if stage == "both":
        known.update(HELD)
    pins = {} if tag == "base" else dict(enumerate(tag, 47 - len(tag)))
    targets = (
        sorted(HELD)
        if stage == "front"
        else [i for i in range(N) if i not in known and not 34 <= i < 47]
    )
    return known | pins, targets


def solve(g, side, stage, tag, rng):
    mode = Rule(True, 13, side)
    pins, targets = setup(stage, tag)
    state = g.prepare(mode, pins)
    first = g.get(mode, state, rng)
    if isinstance(first, str):
        return {"status": "no", "reason": first}
    examples = [first]
    for _ in range(3):
        proof = g.get(mode, state, rng)
        assert not isinstance(proof, str)
        examples.append(proof)
    required = {}
    for j in targets:
        v = first["pt"][j]
        if any(t["pt"][j] != v for t in examples):
            continue
        for x in AZ:
            if x == v:
                continue
            test = g.prepare(mode, pins | {j: x})
            witness = g.get(mode, test, rng)
            if not isinstance(witness, str):
                examples.append(witness)
                break
        else:
            required[str(j + 1)] = v
    return {"status": "ok", "fixed": required, "proofs": examples}


def report(rows):
    output = {}
    for a in rows:
        k = a["kind"]
        stage = a["stage"]
        name = a["side"]
        store = output.setdefault(k, {}).setdefault(stage, {}).setdefault(name, {})
        if a["status"] == "no":
            store[a["tag"]] = None
            continue
        fixed = a["fixed"]
        rec = {"fixed": fixed}
        if stage == "front":
            rec["correct"] = [p for p, x in fixed.items() if HELD[int(p) - 1] == x]
        if a["tag"] != "base":
            ref = store["base"]["fixed"]
            assert all(fixed.get(i) == v for i, v in ref.items())
            rec["added"] = {i: v for i, v in fixed.items() if i not in ref}
        store[a["tag"]] = rec
    return output


def main():
    with gzip.open(SOURCE / "examples.json.gz", "rt") as f:
        inputs = {k: v[0] for k, v in json.load(f)["data"].items()}
    rng = Random(SEED)
    rows = []
    for stage in ("front", "both"):
        for k, c in inputs.items():
            g = Engine(c, 9)
            for side in SIDES:
                for tag in BRANCH:
                    r = solve(g, side, stage, tag, rng)
                    rows.append({"kind": k, "stage": stage, "side": side, "tag": tag, **r})
            print(stage, k, len(rows), flush=True)
    with gzip.GzipFile(filename=str(HERE / "examples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps({"inputs": inputs, "rows": rows}, separators=(",", ":")).encode())
    d = report(rows)
    (HERE / "results.json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf8")
    for name, s in d["real"].items():
        for side, tests in s.items():
            print(name, side, {k: (v.get("added", v["fixed"]) if v else None) for k, v in tests.items()})


if __name__ == "__main__":
    main()
