"""H272　9列の一定送りで、THA の次の文字の可否を全て検査する。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.width_double_grid.core import AZ, FRONT, HELD, Engine, Rule
from experiments.width_double_grid.trials import cases

HERE = Path(__file__).resolve().parent
SEED = 27247
GIVEN = {"front": FRONT, "both": FRONT | HELD}
SHOW = ["free", "first", "second", "joint"]
SAMPLES = ["real", "shuffle_real", "plant9", "shuffle_plant9"]


def questions():
    asks = {"base": {}}
    for j, x in [(45, "H"), (46, "A"), (46, "E"), (47, "T"), (47, "N")]:
        asks[f"{j}{x}"] = {j - 1: x}
    for prefix in ("", "PLANS", "OURPLANS"):
        for tail in ("THAT", "THAN", "THEN", "THIS", "THE", "THA", "TH", "T"):
            asks[prefix + tail] = dict(enumerate(prefix + tail, 43 - len(prefix)))
    for x in AZ:
        asks["THA" + x] = dict(enumerate("THA" + x, 43))
    return asks


def rules():
    for b in [True, False]:
        for d in [3, 13]:
            for name in SHOW:
                yield Rule(b, d, name)


def summary(rows):
    answer = {}
    for item in rows:
        ok = {k for k, x in item["results"].items() if "key" in x}
        table = answer.setdefault(item["kind"], {}).setdefault(item["known"], {})
        table[item["rule"]] = {
            "allowed": "".join(v for v in AZ if "THA" + v in ok),
            "permitted": [a for a in ok if not a.startswith("THA") or a in ["THA", "THAT", "THAN"]],
            "n": len(ok),
        }
        table[item["rule"]]["permitted"].sort()
    return answer


def main():
    samples = cases()
    rng = Random(SEED)
    rows = []
    for kind in SAMPLES:
        c = samples[kind][0]
        engine = Engine(c, 9)
        for known, public in GIVEN.items():
            for rule in rules():
                item = {"kind": kind, "known": known, "rule": rule.name, "results": {}}
                for tag, extra in questions().items():
                    pins = public | extra
                    state = engine.prepare(rule, pins)
                    attempt = engine.get(rule, state, rng)
                    item["results"][tag] = (
                        {"reason": attempt} if isinstance(attempt, str) else {"key": attempt}
                    )
                rows.append(item)
        print(kind, len(rows), len(engine.sat), flush=True)
    document = {"data": {k: samples[k] for k in SAMPLES}, "rows": rows}
    with gzip.GzipFile(filename=str(HERE / "examples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(document, separators=(",", ":")).encode())
    answer = summary(rows)
    (HERE / "results.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf8")
    for mode, v in answer["real"]["both"].items():
        print(
            mode, v["allowed"], [a for a in v["permitted"] if len(a) < 5 or a.endswith(("THAT", "THAN"))]
        )


if __name__ == "__main__":
    main()
