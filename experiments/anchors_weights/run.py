"""H193　許される送りと2群の置換を数えて、幅を積分消去する。"""

import json
from collections import defaultdict
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations
from math import comb, perm
from pathlib import Path
from random import Random

from experiments.position45_free_order.run import FREE, ORBITS
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
START, WORD = min(CRIBS.items())
F = dict(enumerate(WORD, START))
M = 26
WIDTHS = range(1, 49)
SEED = 19336
TARGET = (35, *range(39, 46), 77)
NAMES = ("free", "small", "periodic")
DIGITS = range(M)
MASK = [[sum(1 << d for d in DIGITS if a * d % 26 == b) for b in DIGITS] for a in DIGITS]
RANGES = [
    (
        sum(1 << d for d in DIGITS if (d - w) % 2 == 0),
        sum(1 << d for d in DIGITS if (d - w) % 2 == 0 and min(d, 26 - d) <= 3),
        int(not w % 2),
    )
    for w in range(2)
]
DEN = (48, 48, 24)


def colors(code, pins):
    bits = {}
    for i, x in pins.items():
        t = (i + 1 + code[i]) % 2
        if bits.setdefault(x, t) != t:
            return 0
    return comb(M - len(bits), 13 - sum(bits.values())) if sum(bits.values()) <= 13 else 0


@lru_cache(65536)
def column(par, obs):
    valid = 2**26 - 1
    for (r, x, y), (s, a, b) in combinations(obs, 2):
        same = MASK[(s - r) % M][(b - y) % M]
        valid &= same if x == a else ~same
    c0 = len({x for r, x, y in obs if (r * par + y) % 2 == 0})
    c1 = len({x for r, x, y in obs if (r * par + y) % 2 == 1})
    return valid, 13 ** len(obs), perm(13, c0) * perm(13, c1)


def weights(code, pins, exact=False):
    rows = [[], [], []]
    for w in WIDTHS:
        buckets = defaultdict(list)
        for i, x in pins.items():
            buckets[i % w].append((i // w, x, code[i]))
        whole, big, small, per = 1, 1, 1, int(w % 2 == 0)
        am, sm, _ = RANGES[w % 2]
        for obs in buckets.values():
            if len(obs) < 2:
                continue
            valid, top, bot = column(w % 2, tuple(obs))
            if not valid & am:
                big = small = per = 0
                break
            ratio = Fr(top, bot) if exact else top / bot
            whole *= ratio
            big *= Fr((valid & am).bit_count(), 13) if exact else (valid & am).bit_count() / 13
            small *= (
                Fr((valid & sm).bit_count(), sm.bit_count())
                if exact
                else (valid & sm).bit_count() / sm.bit_count()
            )
            per &= valid
        for family, value in zip(rows, (big, small, per), strict=True):
            family.append(whole * value)
    return rows


def means(rows, exact=False):
    av = [Fr(sum(a), n) if exact else sum(a) / n for a, n in zip(rows, DEN, strict=True)]
    return av + [sum(av) / 3]


def score(code, first, exact=False):
    return [v / f for v, f in zip(means(weights(code, PUBLIC, exact), exact), first, strict=True)]


def prob(code, extra, base, exact=False):
    n = colors(code, PUBLIC | extra)
    if not n:
        return [0] * 5
    den = colors(code, PUBLIC) * 13 ** len(extra)
    color = Fr(n, den) if exact else n / den
    value = means(weights(code, PUBLIC | extra, exact), exact)
    return [color * v / b if b else None for v, b in zip(value, base, strict=True)] + [color]


def distribution(code, positions, base, exact=False):
    result = {}
    for i in positions:
        known = {x: prob(code, {i: x}, base, exact) for x in AZ if x not in FREE or x == FREE[0]}
        outcomes = [known[FREE[0] if x in FREE else x] for x in AZ]
        totals = list(map(list, zip(*outcomes, strict=True)))
        for row in totals:
            if None not in row:
                assert abs(sum(row) - 1) < 1e-10
        result[i + 1] = totals
    return result


def events(code, base):
    result = {}
    for name, places in [("46=78", (45, 77)), ("45=93", (44, 92)), ("46=94", (45, 93))]:
        values = [prob(code, dict.fromkeys(places, x), base, True) for x in AZ]
        result[name] = [sum(v) for v in zip(*values, strict=True)]
    sums = [0] * 5
    for word, others in ORBITS.items():
        v = prob(code, dict(zip((44, 45, 92, 93), word * 2, strict=True)), base, True)
        sums = [s + p * len(others) for s, p in zip(sums, v, strict=True)]
        if word == "IN":
            result["IN twice"] = v
    result["pair twice"] = sums
    return result


def decimal(obj):
    if isinstance(obj, (tuple, list)):
        return [decimal(x) for x in obj]
    if isinstance(obj, dict):
        return {k: decimal(v) for k, v in obj.items()}
    return float(obj) if isinstance(obj, Fr) else obj


def real(code):
    first = weights(code, F, True)
    full = weights(code, PUBLIC, True)
    prev = means(first, True)
    base = means(full, True)
    pred = [a / b for a, b in zip(base, prev, strict=True)]
    marg = distribution(code, TARGET, base, True)
    joints = events(code, base)
    result = {
        "models": [*NAMES, "mixture", "parity"],
        "widths": list(WIDTHS),
        "first": first,
        "all": full,
        "first_means": prev,
        "all_means": base,
        "holdout": pred,
        "ratios_exact": list(map(str, pred)),
        "alphabet": AZ,
        "marginals": marg,
        "joints": joints,
    }
    print(decimal({"score": pred, "events": joints}), flush=True)
    for i, rows in marg.items():
        print(i, [(AZ[row.index(max(row))], round(float(max(row)), 4)) for row in rows], flush=True)
    return decimal(result)


def shuffle(code, rng):
    result = list(code)
    for bit in range(2):
        places = [i for i, c in enumerate(code) if i not in F and c % 2 == bit]
        for i, j in zip(places, rng.sample(places, len(places)), strict=True):
            result[i] = code[j]
    return result


def plant(kind, w, rng):
    groups = {x: (i + 1 + AZ.index(CT[i])) % 2 for i, x in F.items()}
    unused = [x for x in AZ if x not in groups]
    add = set(rng.sample(unused, 13 - sum(groups.values())))
    groups.update({x: int(x in add) for x in unused})
    shifts = []
    rows = []
    for j in range(w):
        possible = []
        for d in DIGITS:
            if not (1 << d) & RANGES[w % 2][kind]:
                continue
            pins = [(x, (AZ.index(CT[i]) - (i // w) * d) % 26) for i, x in F.items() if i % w == j]
            p = dict(pins)
            if len(set(pins)) == len(p) == len(set(p.values())):
                possible.append((d, p))
        d, p = rng.choice(possible)
        for b in (0, 1):
            blank = [x for x in AZ if groups[x] == b and x not in p]
            target = [y for y in DIGITS if (y + j + 1) % 2 == b and y not in p.values()]
            rng.shuffle(target)
            p.update(zip(blank, target, strict=True))
        shifts.append(d)
        rows.append("".join(AZ[p[x]] for x in AZ))
    pt = "".join(PUBLIC.get(i, rng.choice(AZ)) for i in range(len(CT)))
    code = [
        (AZ.index(rows[i % w][AZ.index(x)]) + (i // w) * shifts[i % w]) % M for i, x in enumerate(pt)
    ]
    assert all(CT[i] == AZ[code[i]] for i in F)
    # 列を縦に処理し、刻字表自体を回転させて全長を照合。
    for j, (key, d) in enumerate(zip(rows, shifts, strict=True)):
        wheel = AZ
        for y, x in zip(code[j::w], pt[j::w], strict=True):
            assert key[AZ.index(x)] == AZ[wheel.index(AZ[y])]
            wheel = wheel[d:] + wheel[:d]
    return code, pt


def hits(code, pt):
    base = means(weights(code, PUBLIC))
    out = distribution(code, (35, 45, 77), base)
    return [
        int(
            row[AZ.index(pt[pos - 1])] >= max(row) - 1e-12
            and sum(x >= max(row) - 1e-12 for x in row) == 1
        )
        for pos, options in out.items()
        for row in options[3:4]
    ]


def main():
    rng = Random(SEED)
    code = [AZ.index(c) for c in CT]
    first = means(weights(code, F))
    assert all(first)
    report = real(code)
    null = [score(shuffle(code, rng), first) for _ in range(999)]
    upper = [
        (1 + sum(v >= p - 1e-11 for v in vals)) / 1000
        for p, vals in zip(report["holdout"], zip(*null), strict=True)
    ]
    print("upper", upper, flush=True)
    cases = {}
    for kind, (n, w) in enumerate(zip(NAMES, (9, 9, 16), strict=True)):
        trials = []
        for _ in range(64):
            trial, pt = plant(kind, w, rng)
            negative = shuffle(trial, rng)
            assert colors(trial, PUBLIC) == colors(negative, PUBLIC) > 0
            p = score(trial, first)
            q = score(negative, first)
            trials.append([p, q, hits(trial, pt), hits(negative, pt)])
        cases[n] = trials
        print(n, sum(a[kind] > b[kind] + 1e-11 for a, b, *_ in trials), flush=True)
    payload = {"seed": SEED, "actual": report, "upper": upper, "null": null, "controls": cases}
    (HERE / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
