"""H272　9列を回転させて全位置の刻字を再構成し、矛盾は列ごとの全分岐で点検。"""

import gzip
import json
from collections import Counter

from experiments.width_double_grid.audit import Audit, admits, reencrypt, rotate
from experiments.width_that.run import (
    AZ,
    GIVEN,
    HERE,
    SAMPLES,
    questions,
    rules,
    summary,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT


def main():
    with gzip.open(HERE / "examples.json.gz", "rt") as f:
        data = json.load(f)
    saved = data["data"]
    assert saved["real"][0] == CT
    for a in ["real", "plant9"]:
        c = saved[a][0]
        target = saved["shuffle_" + a][0]
        assert sorted(c) == sorted(target)
        assert all(c[i] == target[i] for i in PUBLIC)
        assert all((AZ.index(x) - AZ.index(y)) % 2 == 0 for x, y in zip(c, target, strict=True))
    synth, secret = saved["plant9"]
    reencrypt(synth, secret["used"], 9, PUBLIC)
    rotate(
        synth,
        secret["used"]["pt"],
        secret["tables"],
        [AZ.index(d) for d in secret["used"]["d"]],
        secret["odd"],
    )
    counters = Counter()
    seen = set()
    audit = {k: Audit(saved[k][0], 9) for k in SAMPLES}
    for item in data["rows"]:
        kind, g, mode = item["kind"], item["known"], item["rule"]
        seen.add((kind, g, mode))
        c = saved[kind][0]
        tab = item["results"]
        assert set(tab) == set(questions())
        for test, target in questions().items():
            extra = GIVEN[g] | target
            entry = tab[test]
            counters["queries"] += 1
            if "key" in entry:
                k = entry["key"]
                assert admits(k, mode)
                counters["pair_tables"] += reencrypt(c, k, 9, extra)
                counters["feasible"] += 1
            else:
                audit[kind].reject(mode, extra)
                counters["excluded"] += 1
    assert seen == {(k, g, x.name) for k in SAMPLES for g in GIVEN for x in rules()}
    assert len(seen) == len(data["rows"])
    final = json.loads((HERE / "results.json").read_text())
    assert final == summary(data["rows"])
    for group in GIVEN:
        v = final["real"][group]
        for name in v:
            if name.endswith(("second", "joint")):
                assert "47T" not in v[name]["permitted"]
                assert "THAT" not in v[name]["permitted"]
            if name[1] == "3":
                assert "47T" not in v[name]["permitted"]
            if name.endswith(("first", "joint")):
                assert "46E" not in v[name]["permitted"]
    counters["split_count"] = sum(a.calls["splits"] for a in audit.values())
    (HERE / "verification.json").write_text(json.dumps(counters, indent=2) + "\n", encoding="utf8")
    print(counters)


if __name__ == "__main__":
    main()
