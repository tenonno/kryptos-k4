"""H265　対の並べ替えの不変量と、置換前の刻字による再計算。"""

import gzip
import json
from collections import Counter
from math import isclose

from experiments.width_anchor_location.run import (
    AZ,
    CT,
    DRAWS,
    HERE,
    PUBLIC,
    Joint,
    N,
    evaluate,
    fixtures,
    inputs,
    layout,
    material,
)
from experiments.width_anchor_location.summarize import analyze
from experiments.width_markov.run import Chain
from experiments.width_parity_pairs.verify import check_keys


def pairs(code, s):
    return [code[i : i + 2] for i in range(s, N - 1, 2)]


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    samples = fixtures()
    check_keys(samples)
    m, _ = material()
    doc = json.loads((HERE / "results.json").read_text())
    assert doc == analyze(rows)
    num = 0
    copies = []
    for r, (kind, index, s, c, repeat) in zip(rows, inputs(samples), strict=True):
        assert (r["kind"], r["index"], r["s"], r["code"], r["fine"]) == (kind, index, s, c, repeat)
        table = pairs(c, s)
        if r["status"] == "none":
            assert layout(c, s) is None
            continue
        anchor = r["anchor"] - 1
        actual = r["answer"] - 1
        assert any(i in PUBLIC for i in (anchor, anchor + 1))
        assert c[anchor : anchor + 2] == c[actual : actual + 2]
        different = [
            p
            for p in range(s, N - 1, 2)
            if (p == actual or table.count(c[p : p + 2]) == 1)
            and p not in PUBLIC
            and p + 1 not in PUBLIC
            and all((AZ.index(c[p + j]) - AZ.index(c[actual + j])) % 2 == 0 for j in range(2))
        ]
        assert sorted(different) == sorted(int(k) - 1 for k in r["cells"])
        weights = []
        for location, v in r["cells"].items():
            num += 1
            obs = v["observed"]
            p = int(location) - 1
            assert obs[p : p + 2] == c[anchor : anchor + 2]
            assert c[0 if s else -1] == obs[0 if s else -1]
            assert Counter(pairs(obs, s)) == Counter(table)
            assert all(obs[i] == c[i] for i in PUBLIC)
            assert all((AZ.index(a) - AZ.index(b)) % 2 == 0 for a, b in zip(c, obs, strict=True))
            a, ans, choices = layout(obs, s)
            assert (
                a == anchor + 1
                and ans == p + 1
                and choices == {int(k): cell["observed"] for k, cell in r["cells"].items()}
            )
            if v["status"] == "ok":
                assert all(abs(sum(q.values()) - 1) < 1e-10 for q in v["marginal"].values())
                for i in [0, 1]:
                    if i + anchor in PUBLIC:
                        j = str(i + p + 1)
                        if j in v["marginal"]:
                            assert abs(v["marginal"][j][PUBLIC[i + anchor]] - 1) < 1e-10
            weights.append(v.get("ratio"))
        if r["status"] == "ok":
            assert isclose(r["p"], r["cells"][str(actual + 1)]["ratio"] / sum(weights))
        if kind == "actual":
            assert c == CT
            # 保持した刻字を使ったとき、他の単出刻字対の名称を戻しても同じ。
            z = Chain(m, c)
            answer = r["cells"][str(actual + 1)]
            v = evaluate(
                c, s, Joint(c, m), z.reference, r["seed"] + sorted(different).index(actual), DRAWS
            )
            assert v["marginal"] == answer["marginal"]
            err = abs(v["ratio"] / answer["ratio"] - 1)
            assert err < 1e-10
            copies.append(err)
    out = {
        "rows": len(rows),
        "layouts": num,
        "reencrypted": len(samples),
        "original_order_error": copies,
    }
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
