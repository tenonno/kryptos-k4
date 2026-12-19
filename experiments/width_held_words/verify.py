"""H261　未使用の保留語、分割を直接作った前向き計算、全語条件を別検算。"""

import gzip
import json
from collections import Counter
from itertools import combinations
from unittest.mock import patch

import numpy as np

from experiments.width_held_words.model import (
    AZ,
    HERE,
    PUBLIC,
    SEED,
    SPANS,
    SPLITS,
    open_all,
    train,
)
from experiments.width_held_words.run import CT, fixtures, material, plans, report
from experiments.width_parity_pairs.model import compare
from experiments.width_parity_pairs.verify import check_keys


def forward(lm, known):
    # 標準番号＋位置（0始まり）が奇なら群0。群0の方から全分割を組み立てる。
    zeros = [((i ^ AZ.index(x)) & 1) == 1 for i, x in enumerate(CT)]
    forced = {AZ.index(PUBLIC[i]): zeros[i] for i in known}
    rest = sorted(set(range(26)) - set(forced))
    ways = np.array(list(combinations(rest, 13 - sum(forced.values()))))
    result = 0.0
    for i in range(0, len(ways), 512):
        subset = ways[i : i + 512]
        half = np.zeros((len(subset), 26), bool)
        half[:, [x for x, v in forced.items() if v]] = True
        half[np.arange(len(subset))[:, None], subset] = True
        scores = np.ones(len(subset))
        for block in SPANS:
            if block[0] in known:
                continue
            v = lm[-1] * (half == zeros[block[0]]) * 2
            for pos in block[1:]:
                v = (v @ lm[:26]) * (half == zeros[pos]) * 2
            scores *= v.sum(1)
        result += scores.sum()
    return len(ways), float(result / len(ways))


def cross(rows):
    lm, _ = material()
    a = open_all(CT, lm, SEED, SEED + 1, None, 4096)
    b = compare(CT, lm, SEED + 2, 4096)
    out = {}
    for g, h in zip(a["sides"], b, strict=True):
        assert abs(g["ratio"] / h["ratio"] - 1) < 1e-10
        for i, p in g["p"].items():
            assert np.max(np.abs(np.array(p) - [h["marginal"][i][x] for x in AZ])) < 1e-10
    n, base = forward(lm, PUBLIC)
    assert n == a["parts"] and abs(base / a["base"] - 1) < 1e-10
    for direct, (given, held) in SPLITS.items():
        r = next(x for x in rows if x["direction"] == direct and x["kind"] == "actual")
        with patch.dict(PUBLIC, {i: "?" for i in held}):
            redo = train(CT, lm, given, held, r["seed"], r["part_seed"])
        assert redo == r["train"]
        p = next(x for x in rows if x["direction"] == direct and x["kind"] == "precise")
        c, den = forward(lm, given)
        assert c == p["train"]["parts"] == p["train"]["used"]
        assert n == p["complete"]["parts"] == p["complete"]["used"]
        err = abs(den / p["train"]["base"] - 1)
        parity = (base * n) / (den * c * 0.5 ** len(held))
        assert err < 1e-10 and abs(parity / p["score"]["parity"] - 1) < 1e-10
        out[direct] = {"parts": c, "error": err, "parity": parity, "holdout_masked": True}
    return out


def main():
    tests = fixtures()
    check_keys(tests)
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    doc = json.loads((HERE / "results.json").read_text())
    assert doc == report(rows, tests)
    statuses = Counter()
    for r, (direction, kind, index, code) in zip(rows, plans(tests), strict=True):
        assert (direction, kind, index, code) == (r["direction"], r["kind"], r["index"], r["code"])
        ref = CT if kind in ("actual", "precise", "shuffle") else tests[index]["cipher"]
        given, held = SPLITS[direction]
        assert sorted(code) == sorted(ref)
        assert all((AZ.index(a) - AZ.index(b)) % 2 == 0 for a, b in zip(code, ref, strict=True))
        assert all(code[j] == ref[j] for j in given)
        t = r["train"]
        for u in [t, r["complete"]]:
            for v in [u["q"], *(z["p"] for z in u["sides"] if z["status"] == "ok")]:
                for p in v.values():
                    assert abs(sum(p) - 1) < 1e-9 and min(p) >= 0
        statuses[r["score"]["status"]] += 1
        if r["score"]["status"] != "ok":
            continue
        prob = np.array([v["ratio"] for v in t["sides"]])
        truth = np.array([v["ratio"] for v in r["complete"]["sides"]])
        j = 2 if prob[0] == prob[1] else int(prob.argmax())
        assert t["selected"] == j
        mixed = truth.sum() / prob.sum()
        chosen = mixed if j == 2 else truth[j] / prob[j]
        assert abs(chosen - r["score"]["chosen"]) < 1e-10
        assert abs(mixed - r["score"]["scores"][2]) < 1e-10
        if j != 2:
            hits = sum(
                int(np.argmax(t["sides"][j]["p"][str(i + 1)]) == AZ.index(PUBLIC[i])) for i in held
            )
            assert hits == r["score"]["held_hits"]["chosen"][0]
    out = {"records": len(rows), "keys": len(tests), "status": statuses, "cross": cross(rows)}
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
