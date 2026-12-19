"""H274　直接回転させて等号を照合し、全指定の可否を別実装で検算。"""

import gzip
import json
from collections import Counter

from experiments.width_double_grid.audit import Audit, admits, reencrypt
from experiments.width_hr.run import AZ, HERE, SOURCE, summarize
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT


def main():
    with gzip.open(SOURCE / "examples.json.gz", "rt") as f:
        controls = json.load(f)["data"]
    with gzip.open(HERE / "examples.json.gz", "rt") as f:
        rows = json.load(f)
    report = json.loads((HERE / "results.json").read_text())
    assert report == summarize(rows)
    assert CT == controls["real"][0]
    src, secret = controls["plant9"]
    reencrypt(src, secret["used"], 9, PUBLIC)
    for name in ["real", "plant9"]:
        assert sorted(controls[name][0]) == sorted(controls["shuffle_" + name][0])
    for equality, choices in report["shifts"].items():
        i, j = [int(x) - 1 for x in equality.split("=")]
        found = []
        for v in range(26):
            wheel = AZ
            at = {}
            for p in range(2, len(CT), 9):
                at[p] = wheel.index(CT[p])
                wheel = wheel[v:] + wheel[:v]
            if at[i] == at[j]:
                found.append(v)
        assert found == choices
    counts = Counter()
    seen = set()
    for trial in rows:
        code = controls[trial["kind"]][0]
        mode = trial["mode"]
        audit = Audit(code, 9)
        seen.add((trial["kind"], mode))
        assert set(trial["tests"]) == {
            x + y for x in AZ for y in AZ if x == PUBLIC[29] or y == PUBLIC[65]
        }
        for label, v in trial["tests"].items():
            fixed = PUBLIC | {44: label[0], 47: label[1]}
            if "key" in v:
                k = v["key"]
                assert admits(k, mode)
                reencrypt(code, k, 9, fixed)
                if code == CT:
                    p = k["pt"]
                    assert (p[2] == p[38]) == (p[38] == p[74]) == (p[47] == PUBLIC[65])
                counts["possible"] += 1
            else:
                audit.reject(mode, fixed)
                counts["excluded"] += 1
    assert len(seen) == len(rows) == 24
    (HERE / "verification.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf8")
    print(counts)
    for k, v in report["cases"].items():
        print(k, [(len(w["48_given_45H"]), len(w["45_given_48R"])) for w in v.values()])


if __name__ == "__main__":
    main()
