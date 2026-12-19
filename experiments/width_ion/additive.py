"""H240による事後検査。方格で選んだ首位を周期24の独立二表加算で再検査する。"""

import json
from collections import Counter

from experiments.width_double_add.run import feasibility

from .common import HERE, KNOWN, P, Problem


def leaders(v):
    for k, start in (("io", 34), ("last", 74)):
        rows = v["local"][k]["latin"]["top"]
        if rows:
            yield k, dict(enumerate(rows[0]["text"], start))
    for k in ("latin", "combined"):
        rows = v["long"][k]["top"]
        if rows:
            text = dict(enumerate(rows[0]["text"], 34))
            if k == "combined":
                text.update(enumerate(rows[0]["tail"]["text"], 74))
            yield k, text


def main():
    cases = {}
    counters = Counter()
    for prefix in ("", "reduced_"):
        source = json.loads((HERE / f"{prefix}results.json").read_text("utf8"))
        for name, model in source["models"].items():
            for trial, values in model["trials"].items():
                cipher = source["cases"][trial]["cipher"]
                case = cases.setdefault(
                    trial, {"cipher": cipher, "save": [], "items": {}}
                )
                assert case["cipher"] == cipher
                for k, given in leaders(values):
                    tag = str(min(given) + 1) + "_" + "".join(given.values())
                    if tag not in case["items"]:
                        p = Problem(cipher, P, True, True, "both", KNOWN | given)
                        entry = feasibility(p.prepare(), case["save"])
                        entry.update(
                            positions={i + 1: x for i, x in given.items()}, trials_of=[]
                        )
                        counters[entry["how"]] += 1
                        case["items"][tag] = entry
                    case["items"][tag]["trials_of"].append([prefix + name, k])
            print(prefix + name, dict(counters), flush=True)
    (HERE / "additive.json").write_text(json.dumps(cases, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
