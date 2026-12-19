"""H275　K1〜K3の表現を参考に直前の短い文字列の成立だけを調べる。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.width_double_grid.audit import Audit, admits, reencrypt
from experiments.width_double_grid.core import Engine, Rule
from experiments.width_that.run import HERE as SOURCE
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
BEGIN = max(CRIBS)
AFTER = BEGIN + len(CRIBS[BEGIN])
PHRASES = [
    "THE",
    "A",
    "AND A",
    "WAS A",
    "IT WAS A",
    "X IT WAS A",
    "I SAW A",
    "I MADE A",
    "I FOUND A",
    "A NEW",
    "X",
    "MY",
    "OUR",
    "HIS",
    "THIS",
    "THAT",
    "AT",
    "IN",
    "OF",
]


def requests():
    words = {x: x.replace(" ", "") for x in PHRASES}
    tasks = {x: dict(enumerate(w, BEGIN - len(w))) for x, w in words.items()}
    tasks["X ... X"] = tasks["X"] | {AFTER: "X"}
    tasks["IN ... S"] = tasks["IN"] | {AFTER: "S"}
    for x in AZ:
        tasks.setdefault(x, {BEGIN - 1: x})
    return tasks


def validate(rows, inputs):
    result = {}
    total = hits = 0
    audits = {tag: Audit(v[0], 9) for tag, v in inputs.items()}
    assert len(rows) == len(inputs) * 8
    for row in rows:
        name, mode = row["name"], row["mode"]
        code = inputs[name][0]
        yes = []
        for tag, pins in requests().items():
            value = row["tests"][tag]
            known = PUBLIC | pins
            total += 1
            if isinstance(value, str):
                audits[name].reject(mode, known)
            else:
                assert admits(value, mode)
                reencrypt(code, value, 9, known)
                hits += 1
                yes.append(tag)
        result.setdefault(name, {})[mode] = {
            "phrases": [p for p in yes if len(p) > 1 or p in PHRASES],
            "last": "".join(x for x in AZ if x in yes),
        }
    return {"cases": result, "n": total, "ok": hits, "excluded": total - hits}


def main():
    with gzip.open(SOURCE / "examples.json.gz", "rt") as f:
        inputs = json.load(f)["data"]
    assert inputs["real"][0] == CT
    for tag in ("real", "plant9"):
        assert sorted(inputs[tag][0]) == sorted(inputs["shuffle_" + tag][0])
    rows = []
    rng = Random(27563)
    for name, (code, _) in inputs.items():
        g = Engine(code, 9)
        for parity in (True, False):
            for view in ("free", "first", "second", "joint"):
                rule = Rule(parity, 13, view)
                tests = {}
                for tag, extra in requests().items():
                    state = g.prepare(rule, PUBLIC | extra)
                    tests[tag] = g.get(rule, state, rng)
                rows.append({"name": name, "mode": rule.name, "tests": tests})
    reencrypt(inputs["plant9"][0], inputs["plant9"][1]["used"], 9, PUBLIC)
    results = validate(rows, inputs)
    with gzip.GzipFile(filename=str(HERE / "examples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(results["n"], results["ok"], results["excluded"])
    for k, v in results["cases"]["real"].items():
        print(k, v)
    for name, s in results["cases"].items():
        print(name, len(s["pa_first"]["phrases"]), len(s["pa_first"]["last"]))


if __name__ == "__main__":
    main()
