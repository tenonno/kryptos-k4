"""H247　各鍵で共通表の最高整数点を求め、全体の首位を記録する。"""

import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from .common import (
    EVENTS,
    HERE,
    LIMIT,
    PERMS,
    SEED,
    VIEWS,
    bank,
    coefficients,
    compile_rust,
    constant,
    decode,
    excluded,
    maximum,
    sample,
    samples,
)


def main():
    keys = bank()
    w = coefficients()
    tests, secret = samples(keys, w)
    cases = {name: {"cipher": c} for name, c in tests.items()}
    report = {
        "seed": SEED,
        "events": EVENTS,
        "secret": secret,
        "keys": len(keys),
        "assignments": len(keys) * PERMS,
        "cases": cases,
    }
    supplement = "--omit-only" in sys.argv
    if supplement:
        original = json.loads((HERE / "results.json").read_text("utf8"))
        assert original["secret"] == secret
        for label, d in cases.items():
            assert d["cipher"] == original["cases"][label]["cipher"]
            d.update(original["cases"][label])
    with tempfile.TemporaryDirectory(prefix="k4_247_") as path:
        exe = compile_rust(HERE.parent / "anchors_near_english/maximize.rs", Path(path) / "max.exe")
        for view in VIEWS:
            if supplement and view != "omit":
                continue
            offset = constant(w, view)
            for name, c in tests.items():
                start = perf_counter()
                rows = []
                for j, key in enumerate(keys):
                    left = LIMIT - (perf_counter() - start)
                    if left <= 0:
                        raise TimeoutError((view, name, len(rows)))
                    row = maximum(exe, decode(key, c), view, w, offset, left)
                    row["index"] = j + 1
                    rows.append(row)
                    if (j + 1) % 100 == 0:
                        print(
                            view,
                            name,
                            j + 1,
                            max(r["value"] for r in rows),
                            round(perf_counter() - start, 2),
                            flush=True,
                        )
                best = max(r["value"] for r in rows)
                leaders = [r for r in rows if r["value"] == best]
                first = leaders[0]
                proof = sample(keys[first["index"] - 1], c, first["order"], w)
                if view == "omit":
                    proof["removed"] = excluded(proof["example"]["pt"], w)
                    assert sum(proof["segments"]) - sum(proof["removed"]) == best
                else:
                    assert sum(proof["segments"][:: 1 if view == "all" else 2]) == best
                cases[name][view] = {
                    "rows": rows,
                    "top": best,
                    "leader": first["index"],
                    "ties": sum(r["ties"] for r in leaders),
                    "leaders": [r["index"] for r in leaders],
                    **proof,
                }
                print(view, name, len(rows), best, first["index"], proof["example"]["pt"], flush=True)
                (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
