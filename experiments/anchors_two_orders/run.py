"""H195　二つの基本表の関係を固定した全候補検査。"""

import json
import subprocess
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from experiments.anchors_shared_columns.algebra import (
    AZ,
    BLOCKS,
    COL,
    CT,
    NUM,
    PAIRS,
    PHASE,
    POS,
    ROW,
    W,
)
from experiments.anchors_shared_columns.run import ALT, FIRST, LINKS, PROTECTED, SECOND
from k4.data import CRIB_CHARS as PUBLIC

HERE = Path(__file__).resolve().parent
SEED = 19545
SPARE = "".join(x for x in AZ if x not in PUBLIC.values())
SMALL = {1, 3, 23, 25}


def synthetic(rng, swap):
    # H191 と同じ反復位置を用い、表の関係と送りを規定する。
    for _ in range(50000):
        word = "HA" if swap else "IN"
        given = PUBLIC | {42: PUBLIC[32], 43: PUBLIC[33]} | dict(zip(PAIRS, word * 2, strict=True))
        for i in (50, 51):
            given[i] = given[i + 30] = rng.choice(AZ)
        text = "".join(given.get(i, rng.choice(AZ)) for i in POS)
        if len({text[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 3:
            continue
        labels = {x: (i + 1 + NUM[CT[i]]) % 2 for i, x in PUBLIC.items()}
        spare = [b for b in (0, 1) for _ in range(13 - list(labels.values()).count(b))]
        rng.shuffle(spare)
        labels.update({x: spare.pop() for x in SPARE})
        odd = "".join(x for x in AZ if labels[x])
        groups = [[x for x in AZ if labels[x] == b] for b in (0, 1)]
        for g in groups:
            rng.shuffle(g)
        one = "".join(groups[j % 2].pop() for j in range(26))
        two = one.translate(str.maketrans("NT", "TN")) if swap else one[0] + one[:0:-1]
        tables = [one, two]
        d = [rng.choice(sorted(SMALL)) for _ in range(W)]
        b = [2 * rng.randrange(13) + PHASE[j] for j in range(W)]

        def encode(i, tables=tables, text=text, b=b, d=d):
            j = COL[i]
            return (tables[int(ALT[j])].index(text[i]) + b[j] + ROW[i] * d[j]) % 26

        for i, k in LINKS:
            b[COL[k]] = (b[COL[k]] + encode(i) - encode(k)) % 26
        c = "".join(AZ[encode(i)] for i in POS)
        if len({c[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 3:
            continue
        assert all(c[i] == c[j] and text[i] == text[j] for i, j in LINKS)
        return c, {
            "mask": ALT,
            "pt": text,
            "odd": odd,
            "alphabet": tables,
            "d": "".join(AZ[v] for v in d),
            "b": "".join(AZ[v] for v in b),
            "rule": "NT" if swap else "25",
        }
    raise RuntimeError(swap)


def inputs():
    rng = Random(SEED)
    data = {"real": CT}
    truth = {}
    for name in ("reverse", "swap"):
        data[name], truth[name] = synthetic(rng, name == "swap")
    hidden = sorted(set(POS) - set(PUBLIC) - PROTECTED)
    for name, c in list(data.items()):
        out = list(c)
        for i, j in zip(hidden, rng.sample(hidden, len(hidden)), strict=True):
            out[i] = c[j]
        data[name + "_shuffle"] = "".join(out)
    return data, truth


def decode(c, raw):
    mask, factor, x, y, bit = map(int, raw[:5])
    mask = f"{mask:09b}"
    v = list(map(NUM.get, raw[-1]))

    def lift(n, q):
        return n + 13 * ((n ^ q) & 1)

    b = [lift(k, PHASE[j]) for j, k in enumerate(v[:W])]
    d = [lift(k, 1) for k in v[W : 2 * W]]
    names = {}
    exchange = {}
    if x < 26:
        u, t = [lift(k, bit) for k in v[18:]]
        names = {u: AZ[x], t: AZ[y]}
        exchange = {u: t, t: u}
    inv = pow(factor, -1, 26)
    ranks = []
    for i, z in enumerate(c):
        j = COL[i]
        r = (NUM[z] - b[j] - d[j] * ROW[i]) % 26
        if mask[j] == "1":
            r = exchange.get(r, r * inv % 26)
        ranks.append(r)
        if i in PUBLIC:
            assert names.setdefault(r, PUBLIC[i]) == PUBLIC[i]
    spare = iter(sorted(set(AZ) - set(names.values())))
    one = "".join(names[k] if k in names else next(spare) for k in range(26))
    tables = [one]
    if "1" in mask:
        tables.append("".join(one[exchange.get(k, k * inv % 26)] for k in range(26)))
    return {
        "mask": mask,
        "pt": "".join(one[k] for k in ranks),
        "odd": "".join(sorted(one[1::2])),
        "alphabet": tables,
        "d": "".join(AZ[k] for k in d),
        "b": "".join(AZ[k] for k in b),
        "rule": (AZ[x] + AZ[y] if x < 26 else str(factor)),
    }


def summarize(models):
    def domain(z):
        return SPARE if z in SPARE else z

    def project(i):
        return "".join(sorted(set("".join(domain(m["pt"][i]) for m in models))))

    def pairs(s):
        x, y = s
        return {a + b for a in domain(x) for b in domain(y) if (a == b) == (x == y)}

    sites = {i + 1: project(i) for i in POS if i not in PUBLIC}
    return {
        "count": len(models),
        "rules": dict(Counter(m["rule"] for m in models)),
        "masks": dict(Counter(m["mask"] for m in models)),
        "forced": {i: s for i, s in sites.items() if len(s) == 1},
        "sites": sites if models else {},
        "equal46_78": sorted({m["pt"][45] == m["pt"][77] for m in models}),
        "pairs": sorted(set().union(*(pairs(s) for s in {m["pt"][44:46] for m in models}))),
    }


def run(exe, c, swap, early):
    known = FIRST if early else PUBLIC
    hold = sorted(SECOND) if early else []
    v = [int(swap), int(early), len(hold), *hold]
    for i, z in enumerate(c):
        v.extend([NUM[z], NUM.get(known.get(i), 26)])
    proc = subprocess.run([exe], input=" ".join(map(str, v)), capture_output=True, check=True, text=True)
    models = []
    forecasts = Counter()
    stats = {}
    for line in proc.stdout.splitlines():
        tag, *raw = line.split()
        if tag == "S":
            stats.update(
                zip(
                    [
                        "models",
                        "early",
                        "systems",
                        "tested",
                        "accepted",
                        "cut",
                        "valid",
                    ],
                    map(int, raw),
                    strict=True,
                )
            )
        elif tag == "D":
            stats["dimensions"] = {k: int(n) for k, n in enumerate(raw) if int(n)}
        elif tag == "F":
            forecasts[raw[-1]] += 1
        else:
            assert tag == "K"
            models.append(decode(c, raw))
    assert stats["accepted"] == len(models)
    if early:
        hits = sum(
            n * sum(z == SECOND[i] for i, z in zip(hold, s, strict=True)) for s, n in forecasts.items()
        )
        return {"stats": stats, "forecasts": forecasts, "hits": hits}
    small = [m for m in models if set(map(NUM.get, m["d"])) <= SMALL]
    return {
        "stats": stats,
        "all": summarize(models),
        "small": summarize(small),
        "by_rule": {
            rule: summarize([m for m in models if m["rule"] == rule])
            for rule in sorted({m["rule"] for m in models})
        },
        "samples": models,
    }


def main():
    data, truth = inputs()
    cases = {}
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "orders.exe"
        subprocess.run(
            ["rustc", "-O", "-C", "codegen-units=1", HERE / "search.rs", "-o", exe],
            check=True,
        )
        for name, c in data.items():
            case = {
                "cipher": c,
                "pairs": "".join(dict.fromkeys(c[i : i + 2] for i in BLOCKS)),
                "last": c[-1],
            }
            cases[name] = case
            for kind in ("affine", "swap"):
                early = run(exe, c, kind == "swap", True)
                sub = run(exe, c, kind == "swap", False)
                sub["early"] = early
                case[kind] = sub
                a = sub["all"]
                print(
                    name,
                    kind,
                    sub["stats"],
                    sub["small"]["count"],
                    a["rules"],
                    a["forced"],
                    len(a["pairs"]),
                    early,
                    flush=True,
                )
    result = {
        "seed": SEED,
        "direction": "先頭から9列、上から各行を左→右。初期値 b と送り d は A=0。二字組は平文対の初出順に pairs を2字ずつ割当、末字は last。",
        "truth": truth,
        "cases": cases,
    }
    (HERE / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
