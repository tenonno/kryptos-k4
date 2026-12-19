"""H274　45 H または48 R だけを指定して相手を全検査。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.width_double_grid.core import AZ, CT, FRONT, HELD, Engine, Rule
from experiments.width_that.run import HERE as SOURCE

HERE = Path(__file__).resolve().parent
SEED = 27448
PINS = FRONT | HELD
H = PINS[29]
R = PINS[65]
QUERIES = sorted({(H, x) for x in AZ} | {(x, R) for x in AZ})


def shifts():
    out = {}
    for a, b in [(3, 39), (39, 75), (48, 66), (30, 93)]:
        x, y = AZ.index(CT[a - 1]), AZ.index(CT[b - 1])
        out[f"{a}={b}"] = [d for d in range(26) if (x + (b - a) // 9 * d - y) % 26 == 0]
    return out


def summarize(rows):
    out = {"shifts": shifts(), "cases": {}}
    for v in rows:
        valid = [k for k, r in v["tests"].items() if "key" in r]
        result = {
            "48_given_45H": "".join(k[1] for k in valid if k[0] == H),
            "45_given_48R": "".join(k[0] for k in valid if k[1] == R),
        }
        result["steps"] = sorted({AZ.index(v["tests"][w]["key"]["d"][2]) for w in valid if w[1] == R})
        out["cases"].setdefault(v["kind"], {})[v["mode"]] = result
    return out


def main():
    with gzip.open(SOURCE / "examples.json.gz", "rt") as f:
        data = json.load(f)["data"]
    rows = []
    rng = Random(SEED)
    for kind, (code, _) in data.items():
        engine = Engine(code, 9)
        for parity in (True, False):
            for side in ["first", "second", "joint"]:
                rule = Rule(parity, 13, side)
                tests = {}
                for a, b in QUERIES:
                    state = engine.prepare(rule, PINS | {44: a, 47: b})
                    key = engine.get(rule, state, rng)
                    tests[a + b] = {"no": key} if isinstance(key, str) else {"key": key}
                rows.append({"kind": kind, "mode": rule.name, "tests": tests})
    with gzip.GzipFile(filename=str(HERE / "examples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    ans = summarize(rows)
    (HERE / "results.json").write_text(json.dumps(ans, indent=2) + "\n", encoding="utf8")
    print(ans["shifts"], ans["cases"]["real"])


if __name__ == "__main__":
    main()
