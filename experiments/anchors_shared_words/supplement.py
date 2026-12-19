"""制約判定が時間上限に達した組だけを別の順で調べる。"""

import gzip
import json
from random import Random

from .probe import inspect
from .run import HERE, SCOPES, SEED, Problem, aggregate, build, given, save


def main():
    result = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    keys = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    for name, case in result["cases"].items():
        c = case["cipher"]
        samples = keys["cases"][name]["samples"]
        for scope in SCOPES:
            sub = case[scope]
            small = scope == "small"
            changed = False
            for key, row in sub["records"].items():
                for mask in list(row["pending"]):
                    st = build(Problem(c, given(key)), mask, small)
                    model = inspect(st, Random(SEED))
                    if model is None:
                        print("unresolved", name, scope, key, mask)
                        continue
                    if model:
                        row["ok"][mask] = len(samples)
                        samples.append(model)
                    row["pending"].remove(mask)
                    changed = True
                    sub.setdefault("supplement", []).append([key, mask, bool(model)])
                    print(name, scope, key, mask, bool(model))
            if changed:
                sub["summary"] = aggregate(
                    result["words"][scope],
                    sub["records"],
                    samples,
                    c,
                    small,
                    name == "real",
                )
    save(result, keys)


if __name__ == "__main__":
    main()
