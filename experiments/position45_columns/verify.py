"""公開位置対と全単射の個数を使った別計算。探索の関数は共有しない。"""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import factorial, gcd, prod
from pathlib import Path

from k4.data import CRIB_CHARS, CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).parent
TARGET = (45, 46, 93, 94)
COLUMNS = tuple((i - 1) % 9 for i in TARGET)
DATA = {i + 1: x for i, x in CRIB_CHARS.items()}
PUBLIC = {i: (x, CT[i - 1]) for i, x in DATA.items()}
FIRST, SECOND = [{s + k + 1: x for k, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
CODE = "".join(CT[i - 1] for i in TARGET)
N = len(AZ)


def color(i, y):
    return (i ^ AZ.index(y)) & 1


def permitted(entries, limit):
    """同じ列で刻字差が送りの倍数になることと平文字が同じことの同値性を使う。"""
    out = []
    for step in range(-limit, limit + 1, 2):
        if step == -N // 2:
            continue
        if all(
            (x == w) == ((AZ.index(y) - AZ.index(z) - (i - k) // 9 * step) % N == 0)
            for (i, (x, y)), (k, (w, z)) in combinations(entries.items(), 2)
        ):
            out.append(step % N)
    return sorted(out)


def count(entries, limit):
    # 群分けを一つ固定した場合にこの列の1文字追加を許す完全表の個数。
    fixed = [{x for i, (x, y) in entries.items() if color(i, y) == q} for q in (0, 1)]
    if fixed[0] & fixed[1]:
        return 0
    return len(permitted(entries, limit)) * prod(factorial(N // 2 - len(s)) for s in fixed)


def precompute(limit, saved):
    rows = [{i: pair for i, pair in PUBLIC.items() if (i - 1) % 9 == j} for j in range(9)]
    steps = [permitted(row, limit) for row in rows]
    assert steps == saved["steps"] and prod(map(len, steps)) == saved["vectors"]
    labels = {x: color(i, y) for i, (x, y) in PUBLIC.items()}
    unknown = [x for x in AZ if x not in labels]
    groups = [
        set(odd) | {x for x in labels if labels[x]}
        for odd in combinations(unknown, N // 2 - sum(labels.values()))
    ]
    assert len(groups) == saved["partitions"]
    base = [count(row, limit) for row in rows]
    assert prod(base) * len(groups) == saved["keys"]
    # 公開対応の他に1つの対応を置いた場合を再び全送りで個別に数え直す。
    rows4 = []
    for i, col in zip(TARGET, COLUMNS):
        detail = {}
        for x, y in product(AZ, repeat=2):
            q = color(i, y)
            detail[x, y] = 0 if labels.get(x, q) != q else count(rows[col] | {i: (x, y)}, limit)
        rows4.append(detail)

    # 分割によって未登場文字の名前だけが入れ替わる。同じ4刻字への二文字一致を数える。
    used = prod(base[j] for j in range(9) if j not in COLUMNS)
    actual = {}
    for x, y in product(AZ, repeat=2):
        assignment = (x + y) * 2
        n = used * prod(d[a, b] for d, a, b in zip(rows4, assignment, CODE))
        if n:
            n *= sum(
                all((a in g) == color(i, b) for a, i, b in zip(assignment, TARGET, CODE)) for g in groups
            )
        if n:
            actual[x + y] = n
    assert len(actual) == saved["allowed"]
    assert actual == {pair: int(n) for n, words in saved["groups"].items() for pair in words}
    assert sum(actual.values()) == saved["counts"]["11"]

    def likelihood(g, a, b):
        weights = {}
        for c, d in product(AZ, repeat=2):
            qa, qb = color(TARGET[a], c), color(TARGET[b], d)
            weights[c, d] = sum(rows4[a][x, c] * rows4[b][x, d] for x in AZ if (x in g) == qa == qb)
        denom = base[COLUMNS[a]] * base[COLUMNS[b]]
        assert sum(weights.values()) == N * denom
        norm = gcd(denom, *weights.values())
        return {k: z // norm for k, z in weights.items()}, denom // norm

    left, m = likelihood(groups[0], 0, 2)
    right, n = likelihood(groups[0], 1, 3)
    assert (left, m) == likelihood(groups[-1], 0, 2)
    assert (right, n) == likelihood(groups[-1], 1, 3)
    u, v = left[CODE[0], CODE[2]], right[CODE[1], CODE[3]]
    assert Fraction(u, m) == Fraction(saved["first"]["exact"])
    assert Fraction(v, n) == Fraction(saved["second"]["exact"])
    assert Fraction(u * v, m * n) == Fraction(saved["joint"]["exact"])
    for a, b in product((0, 1), repeat=2):
        tally = (u if a else m - u) * (v if b else n - v)
        assert saved["counts"][str(a) + str(b)] * m * n == saved["keys"] * tally
    return left, right, m * n


def compare(tables, record, controls):
    left, right, denominator = tables

    def wt(text):
        a, b, c, d = text
        return left[a, c] * right[b, d]

    histograms = {s: Counter() for s in record["inference"]}
    # 前方の2字と後方の2字を、そのまま26^4通り全列挙する。
    for a, b, c, d in product(AZ, repeat=4):
        k = left[a, c] * right[b, d]
        histograms["all"][k] += 1
        if (AZ.index(a) - AZ.index(c)) % 2 or (AZ.index(b) - AZ.index(d)) % 2:
            continue
        histograms["aligned"][k] += 1
        if a == c and b == d:
            histograms["repeat"][k] += 1
            if not (AZ.index(a) % 2 or AZ.index(b) % 2):
                histograms["repeat_even"][k] += 1
    real = wt(CODE)
    for stratum, hist in histograms.items():
        saved = record["inference"][stratum]
        total = sum(hist.values())
        assert total == saved["outputs"]
        same = sum(v * w for v, w in hist.items())
        other = denominator * total - same
        # 両仮説を同率で与え、各観測で大きい方の確率を足す。
        best = sum(w * max(v * other, (denominator - v) * same) for v, w in hist.items())
        acc = Fraction(best, 2 * same * other)
        ratio = Fraction(real * other, (denominator - real) * same)
        for field, x in [
            ("mean", Fraction(same, total * denominator)),
            ("total_variation", 2 * acc - 1),
            ("balanced_accuracy", acc),
            ("likelihood_ratio", ratio),
        ]:
            assert saved[field]["exact"] == str(x) and saved[field]["decimal"] == float(x)
        if stratum in controls:
            for kind, case in controls[stratum].items():
                count = Counter()
                assert len(case["observed"]) == 128
                for text in case["observed"]:
                    assert stratum != "repeat" or text[:2] == text[2:]
                    v = wt(text)
                    assert kind != "same" or v
                    assert kind != "different" or v < denominator
                    margin = v * other - (denominator - v) * same
                    count["same" if margin > 0 else "different" if margin < 0 else "tie"] += 1
                assert dict(count) == case["decisions"]


def check_links(limit, record):
    for public, field in [(FIRST, "links_early"), (DATA, "links")]:
        cols = [[i for i in range(1, len(CT) + 1) if (i - 1) % 9 == j] for j in range(9)]
        predicted = {}
        for j, col in enumerate(cols):
            ds = permitted({i: PUBLIC[i] for i in col if i in public}, limit)
            base = {i: {d: (AZ.index(CT[i - 1]) - (i - 1) // 9 * d) % N for d in ds} for i in col}
            for i in col:
                if i in TARGET:
                    links = {str(k): [d for d in ds if base[i][d] == base[k][d]] for k in col if k != i}
                    common = [int(k) for k, options in links.items() if len(options) == len(ds)]
                    assert record[field][str(i)] == {
                        "column": j + 1,
                        "steps": ds,
                        "forced": common,
                        "matches": {k: options for k, options in links.items() if options},
                    }
                elif public == FIRST and i not in FIRST:
                    for x in set(FIRST.values()):
                        if all(
                            any(base[i][d] == base[k][d] for k in col if FIRST.get(k) == x) for d in ds
                        ):
                            predicted[str(i)] = x
        if public == FIRST:
            held = {s: x for s, x in predicted.items() if int(s) in SECOND}
            assert record["front"] == {
                "held": held,
                "hits": sum(SECOND[int(k)] == x for k, x in held.items()),
                "predicted": {k: v for k, v in predicted.items() if k not in held},
            }


def encrypt(sample, allowed_steps):
    assert sample["direction"] == "forward" and sample["columns"] == sample["output"] == AZ
    assert sample["first_column"] == 1 and sample["first_row_shift"] == 0
    table, steps = sample["tables"], sample["steps"]
    assert len(table) == len(steps) == 9 and len(set(sample["odd"])) == N // 2
    for j, row in enumerate(table):
        assert sorted(row) == list(AZ) and steps[j] in allowed_steps[j]
        assert all((x in sample["odd"]) == color(j + 1, y) for x, y in zip(AZ, row))
    plain = sample["plaintext"]
    assert len(plain) == len(CT) and check_cribs(plain) == (len(DATA),) * 2
    rotors = [AZ for _ in table]
    ct = ""
    for i, x in enumerate(plain):
        j = i % len(table)
        ct += rotors[j][AZ.index(table[j][AZ.index(x)])]
        d = steps[j]
        rotors[j] = rotors[j][d:] + rotors[j][:d]
    assert ct == CT
    return "".join(plain[i - 1] for i in TARGET)


def main():
    results, witnesses, controls = [
        json.loads((HERE / (name + ".json")).read_text("utf-8"))
        for name in ("results", "examples", "controls")
    ]
    for limit, record in results["real"].items():
        tables = precompute(int(limit), record)
        compare(tables, record, controls[limit])
        check_links(int(limit), record)
        group = witnesses[limit]
        assert sorted(group["same"]) == sorted(s for words in record["groups"].values() for s in words)
        for pair, sample in group["same"].items():
            assert encrypt(sample, record["steps"]) == pair * 2
        assert set(group["different"]) == {"01", "10", "00"}
        for kind, sample in group["different"].items():
            a, b, c, d = encrypt(sample, record["steps"])
            assert kind == str(int(a == c)) + str(int(b == d))
        print(limit, record["allowed"], "pairs;", record["allowed"] + 3, "witnesses;", N**4, "outputs")


if __name__ == "__main__":
    main()
