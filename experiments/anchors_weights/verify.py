"""H193　各列の送りを全て回し、空きマスから未知位置の条件付き分布を検算。"""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import isclose
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FRONT = {i: x for i, x in PUBLIC.items() if i < 34}
Q = [(i + AZ.index(y)) % 2 for i, y in enumerate(CT, 1)]
COLORS = {x: Q[i] for i, x in PUBLIC.items()}
ORDERS = ("free", "small", "periodic")


def tables(keys, w, kind):
    if kind == "periodic" and w % 2:
        return 0, []
    rng = {"free": range(-12, 14), "small": range(-3, 4), "periodic": [0]}[kind]
    choices = [d for d in rng if d % 2 == w % 2]
    groups = []
    factor = Fraction(1)
    for j in range(w):
        configs = []
        cols = [k for k in range(j, len(CT), w) if k in keys]
        for d in choices:
            t = {}
            for k in cols:
                h = (AZ.index(CT[k]) - d * (k // w)) % 26
                if h in t and t[h] != keys[k] or h not in t and keys[k] in t.values():
                    break
                t[h] = keys[k]
            else:
                configs.append((d, t))
        if not configs:
            return 0, []
        left = [13, 13]
        seen = set()
        for k in cols:
            factor *= 13
            if keys[k] not in seen:
                seen.add(keys[k])
                factor /= left[Q[k]]
                left[Q[k]] -= 1
        factor *= Fraction(len(configs), len(choices))
        groups.append(configs)
    return factor, groups


def conditional(w, groups, more):
    required = COLORS.copy()
    p = 1.0
    grouped = defaultdict(list)
    for i, x in more:
        if x not in required:
            p *= (13 - sum(bit == Q[i] for bit in required.values())) / (26 - len(required))
            required[x] = Q[i]
        if required[x] != Q[i]:
            return 0.0
        grouped[i % w].append((i, x))
    for j, pts in grouped.items():
        subtotal = 0.0
        for d, cells in groups[j]:
            chance = 1.0
            known = dict(cells)
            for i, x in pts:
                y = (AZ.index(CT[i]) - d * (i // w)) % 26
                if y in known:
                    if x != known[y]:
                        chance = 0
                        break
                elif x in known.values():
                    chance = 0
                    break
                else:
                    chance /= 13 - sum(k % 2 == y % 2 for k in known)
                    known[y] = x
            subtotal += chance
        p *= subtotal / len(groups[j])
        if not p:
            return 0.0
    return p


def main():
    report = json.loads((HERE / "results.json").read_text())
    result = report["actual"]
    hist = []
    for num, kind in enumerate(ORDERS):
        prior = posterior = 0
        scores = Counter()
        for w in range(1, 49):
            first, _ = tables(FRONT, w, kind)
            allpins, groups = tables(PUBLIC, w, kind)
            assert isclose(first, result["first"][num][w - 1]) and isclose(
                allpins, result["all"][num][w - 1]
            )
            prior += first
            posterior += allpins
            if not allpins:
                continue
            for pos in result["marginals"]:
                for x in AZ:
                    scores[pos, x] += float(allpins) * conditional(w, groups, [(int(pos) - 1, x)])
            for a, b in [(46, 78), (45, 93), (46, 94)]:
                scores[f"{a}={b}"] += float(allpins) * sum(
                    conditional(w, groups, [(a - 1, x), (b - 1, x)]) for x in AZ
                )
            for x, y in product(AZ, repeat=2):
                p = conditional(w, groups, [(44, x), (45, y), (92, x), (93, y)])
                scores["pair twice"] += float(allpins) * p
                if x + y == "IN":
                    scores["IN twice"] += float(allpins) * p
        assert posterior / prior == Fraction(result["ratios_exact"][num])
        for pos, rows in result["marginals"].items():
            for x, target in zip(AZ, rows[num], strict=True):
                hist.append(abs(scores[pos, x] / float(posterior) - target))
        for ev, row in result["joints"].items():
            hist.append(abs(scores[ev] / float(posterior) - row[num]))
    for j, target in enumerate(result["holdout"]):
        count = sum(row[j] + 1e-11 >= target for row in report["null"])
        assert (count + 1) / 1000 == report["upper"][j]
    assert max(hist) < 1e-12
    print(len(hist), max(hist), report["upper"])


if __name__ == "__main__":
    main()
