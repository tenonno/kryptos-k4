"""H277　実物・鍵を渡さない合成・二種類の並べ替えを同じ手順で比較する。"""

import gzip
import json
from collections import Counter
from fractions import Fraction
from random import Random
from time import perf_counter

from experiments.parity_neighbor.model import (
    AZ,
    BACK,
    CT,
    FRONT,
    HERE,
    MODES,
    PREFIXES,
    PUBLIC,
    SEED,
    Model,
    N,
    U,
    context,
    pins,
    row_count,
    walk,
)

KINDS = ("parity", "matched")
COUNTS = (999, 199)
M = len(MODES)


def shuffle(text, rng):
    return "".join(rng.sample(text, len(text)))


def encrypt(pt, key):
    d, group, form = key["mode"].split(".")
    h = key["initial"]
    ct = [""] * N
    for i in walk(d):
        x = pt[i]
        if form == "shift":
            ab = key["ranks"]
            q = int(x in ab[1])
            z = (ab[q].index(x) + key["k"][h]) % 13
        else:
            ab = key["tables"][h]
            q = int(x in ab[1])
            z = ab[q].index(x)
        c = z if (z + i + 1) % 2 == q else z + 13
        ct[i] = AZ[c]
        h = context(c, i, group)
    return "".join(ct)


def plant(mode, rng):
    _, group, form = mode.split(".")
    rows = row_count(group)
    pt = "".join(PUBLIC[i] if i in PUBLIC else rng.choice(AZ) for i in range(N))
    letters = shuffle(AZ, rng)
    halves = (letters[:13], letters[13:])
    key = {"mode": mode, "initial": rows - 1, "pt": pt}
    if form == "shift":
        key.update(ranks=list(halves), k=[rng.randrange(13) for _ in range(rows)])
    else:
        key["tables"] = [[shuffle(g, rng) for g in halves] for _ in range(rows)]
    return encrypt(pt, key), key


def repeats(code):
    indices = {}
    edges = []
    for i in range(N - 1):
        j = indices.setdefault((i % 2, code[i : i + 2]), i)
        if i != j:
            edges.append((j, i))
    return edges


def controls(code, kind, n, rng):
    constrained = kind == "matched"
    pairs = repeats(code)
    kept = {i + j for pair in pairs for i in pair for j in (0, 1)} if constrained else set()
    pools = [[i for i, x in enumerate(code) if i not in kept and AZ.index(x) % 2 == b] for b in (0, 1)]
    found = set()
    attempt = 0
    while len(found) < n:
        attempt += 1
        if attempt > 1000000:
            raise RuntimeError("シャッフル生成上限", kind)
        seq = list(code)
        for pool in pools:
            for i, j in zip(pool, rng.sample(pool, len(pool)), strict=True):
                seq[i] = code[j]
        c = "".join(seq)
        if c == code or c in found or (constrained and repeats(c) != pairs):
            continue
        found.add(c)
        yield c, attempt


def frac(x):
    return [x.numerator, x.denominator]


def evidence(code):
    # R(両語) に触れる前に、前半・後半それぞれの学習尤度を固定する。
    models = [Model(code, m) for m in MODES]

    def fit(given):
        return [m.solve(given).ratio(len(given)) for m in models]

    a, b = fit(FRONT), fit(BACK)
    c = fit(PUBLIC)
    x, y, z = sum(a, Fraction()), sum(b, Fraction()), sum(c, Fraction())
    forward = z / x if x else Fraction()
    backward = z / y if y else Fraction()
    return {
        "code": code,
        "R": [[frac(u) for u in line] for line in (a, b, c)],
        "predict": [frac(forward), frac(backward)],
        "score": frac(min(forward, backward)),
    }


def block(code, counts, rng):
    out = {"actual": evidence(code)}
    for kind, n in zip(KINDS, counts, strict=True):
        out[kind] = [evidence(c) | {"attempt": j} for c, j in controls(code, kind, n, rng)]
    return out


def score(item):
    return Fraction(*item["score"])


def ranking(actual, neg):
    v = score(actual)
    return {
        "n": len(neg),
        "trials": neg[-1]["attempt"],
        "ties": sum(score(y) == v for y in neg),
        "rank": 1 + sum(score(y) >= v for y in neg),
        "median": float(sorted(score(y) for y in neg)[len(neg) // 2]),
        "positive": sum(score(y) > 0 for y in neg),
        "compatible": {m: sum(y["R"][2][j][0] > 0 for y in neg) for j, m in enumerate(MODES)},
    }


def predicted(m, given):
    # 1語から他の位置へ伝わる平文字。照合用の語を渡さない。
    fixed = {}
    for i in range(N):
        if i in given:
            continue
        allowed = []
        for x in AZ:
            if m.solve(given | {i: x}).ways:
                allowed.append(x)
                if len(allowed) > 1:
                    break
        assert allowed
        if len(allowed) == 1:
            fixed[i + 1] = allowed[0]
    return fixed


def all_sites(m):
    # 未指定の英字は名前を交換しても可否は同じだが、ここでは26字全て直接判定。
    by = {}
    for i in U:
        by[i + 1] = "".join(x for x in AZ if m.solve(PUBLIC | {i: x}).ways)
        assert by[i + 1]
    return by


def details():
    report = {}
    keys = {}
    for name in MODES:
        m = Model(CT, name)
        obj = {}
        keys[name] = {}
        for tag, given in (("front", FRONT), ("back", BACK)):
            val = m.solve(given, True)
            if val.ways:
                keys[name][tag] = val.key
                obj[tag] = predicted(m, given)
            else:
                obj[tag] = {"conflict": m.minimal(given)}
        obj["cases"] = {}
        for tag in PREFIXES:
            g = pins(tag)
            v = m.solve(g, True)
            if not v.ways:
                obj["cases"][tag] = {"conflict": m.minimal(g)}
                if tag == "base":
                    break
            else:
                keys[name][tag] = v.key
                obj["cases"][tag] = {"forced": predicted(m, g), "ways": v.ways, "total": v.total}
        if "base" in keys[name]:
            obj["allowed"] = all_sites(m)
            # 対のどちらへ等号が伝わるか。行・群・出力が同じという直接の十分条件。
            links = {}
            for i in range(N):
                links.setdefault(m.state[i], []).append(i + 1)
            obj["same_state"] = [seq for seq in links.values() if len(seq) > 1]
        report[name] = obj
    return report, keys


def summarize(data):
    real = data["real"]
    plants = data["plants"]
    main = real["actual"]
    results = {
        "modes": MODES,
        "R": {m: [float(Fraction(*a[j])) for a in main["R"]] for j, m in enumerate(MODES)},
        "mixture": [float(sum(Fraction(*x) for x in a) / M) for a in main["R"]],
        "predict": [float(Fraction(*x)) for x in main["predict"]],
        "score": float(score(main)),
    }
    for kind in KINDS:
        s = ranking(main, real[kind])
        diff = [score(p["actual"]) - score(p[kind][0]) for p in plants]
        s["wins"] = sum(d > 0 for d in diff)
        s["equal"] = sum(d == 0 for d in diff)
        s["wins_by_form"] = dict(
            Counter(p["true"]["mode"].split(".")[-1] for p, d in zip(plants, diff, strict=True) if d > 0)
        )
        results[kind] = s
    results["continue"] = score(main) >= 10 and all(
        results[k]["rank"] * 20 <= results[k]["n"] + 1 and results[k]["wins"] >= 25 for k in KINDS
    )
    return results


def write(name, obj):
    if name.endswith(".gz"):
        with gzip.GzipFile(filename=str(HERE / name), mode="wb", mtime=0) as f:
            f.write(json.dumps(obj, separators=(",", ":")).encode())
    else:
        (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def main():
    start = perf_counter()
    rng = Random(SEED)
    fixtures = [plant(m, rng) for m in MODES for _ in range(3)]
    real = block(CT, COUNTS, rng)
    print("実物と対照", round(perf_counter() - start, 2), flush=True)
    plants = [block(c, (1, 1), rng) | {"true": k} for c, k in fixtures]
    data = {"real": real, "plants": plants}
    result = summarize(data)
    print(result, flush=True)
    result["details"], data["keys"] = details()
    write("results.json", result)
    write("trials.json.gz", data)
    print("完了", round(perf_counter() - start, 2))


if __name__ == "__main__":
    main()
