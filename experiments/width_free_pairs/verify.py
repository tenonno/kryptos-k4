"""H267　全単射の補完を直接計数し、合成表は文字順の逆引きで検算する。"""

import gzip
import json
from collections import defaultdict
from itertools import product
from math import perm

import numpy as np

from experiments.width_free_pairs.run import (
    AZ,
    CT,
    HERE,
    SEED,
    N,
    U,
    estimate,
    inputs,
    material,
)
from experiments.width_free_pairs.summarize import report
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import check_cribs


def reencrypt(tests):
    for t in tests:
        p = t["plain"]
        assert check_cribs(p) == (24, 24)
        s = t["start"]
        order = {t["key"][i : i + 2]: i // 2 for i in range(0, len(t["key"]), 2)}
        assert len(order) == 676
        assert "".join(sorted(t["single"])) == AZ
        cipher = [None] * N
        j = 0 if s else N - 1
        cipher[j] = t["single"][AZ.index(p[j])]
        for i in range(s, N - 1, 2):
            k = 26 * AZ.index(p[i]) + AZ.index(p[i + 1])
            pair = next(x for x in order if order[x] == k)
            cipher[i : i + 2] = pair
        assert "".join(cipher) == t["cipher"]


def closed(s):
    restrictions = defaultdict(dict)
    for i in range(s, N - 1, 2):
        a = restrictions[CT[i : i + 2]]
        for k in (0, 1):
            if i + k in PUBLIC:
                assert a.setdefault(k, PUBLIC[i + k]) == PUBLIC[i + k]
    required = [
        [x + y for x, y in product(AZ, repeat=2) if all((x, y)[k] == v for k, v in r.items())]
        for r in restrictions.values()
        if r
    ]
    a = sum(len(set(t)) == len(t) for t in product(*required))
    free = len(restrictions) - len(required)
    ways = a * perm(676 - len(required), free)
    single = 0 if s else N - 1
    ways *= 26 if single not in PUBLIC else 1
    return (ways * 676**48) / (26 ** len(U) * perm(676, len(restrictions)))


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        data = json.load(f)
    rows, tests = data["records"], data["secrets"]
    reencrypt(tests)
    out = json.loads((HERE / "results.json").read_text())
    assert report(rows, tests) == out
    for r, (kind, index, code) in zip(rows, inputs(tests), strict=True):
        assert (kind, index, code) == (r["kind"], r["index"], r["code"])
        src = CT if kind in ["actual", "negative", "precise"] else tests[index]["cipher"]
        assert sorted(code) == sorted(src)
        assert all(code[i] == src[i] for i in PUBLIC)
        for v in r["cases"]:
            if v["status"] == "ok":
                assert all(abs(sum(p.values()) - 1) < 1e-10 for p in v["marginal"].values())
    lm, _ = material()
    test = []
    for s in range(2):
        exact = closed(s)
        uniform = estimate(CT, np.full((27, 26), 1 / 26), s, SEED + s, 65536)
        assert abs(exact - uniform["ratio"]) < 6 * uniform["se"] + 1e-9
        # 改名して全ての偶奇を反転する。新しい記号での推定が同じか。
        other = "".join(AZ[(AZ.index(x) + 1) % 26] for x in CT)
        seed = rows[0]["seed"] + s
        assert estimate(other, lm, s, seed, 16384) == rows[0]["cases"][s]
        alt = estimate(CT, lm, s, SEED + s + 10, 131072, True, False)
        truth = out["precise"][s]
        assert abs(alt["ratio"] - truth["mean"]) < 6 * np.hypot(alt["se"], truth["stderr"])
        test.append(
            {
                "exact": exact,
                "uniform": uniform["ratio"],
                "se_uniform": uniform["se"],
                "renamed": True,
                "rejection": alt["ratio"],
                "se": alt["se"],
                "positive": truth["mean"],
            }
        )
    ans = {"trials": len(rows), "keys": len(tests), "checks": test}
    (HERE / "verification.json").write_text(json.dumps(ans, indent=2) + "\n", encoding="utf8")
    print(ans)


if __name__ == "__main__":
    main()
