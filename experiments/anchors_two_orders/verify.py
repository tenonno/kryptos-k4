"""H195　加算方向の疎な方程式と、H191 の独立した2方式の再暗号化。"""

import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from experiments.anchors_shared_columns.verify import SPARE, STATS, check
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
NUM = AZ.index


def rows_add(rows, vals, target):
    """疎な前進消去。係数辞書と右辺を渡す。"""
    while vals:
        j = min(vals)
        k = vals.pop(j) % 13
        if not k:
            continue
        if j not in rows:
            inv = pow(k, -1, 13)
            rows[j] = (
                {i: v * inv % 13 for i, v in vals.items() if v % 13},
                target * inv % 13,
            )
            return True
        row, w = rows[j]
        target -= k * w
        for h, v in row.items():
            vals[h] = vals.get(h, 0) - k * v
    return not target % 13


def solutions(rows, n):
    free = sorted(set(range(n)) - set(rows))
    assert len(free) <= 3
    for values in product(range(13), repeat=len(free)):
        state = dict(zip(free, values, strict=True))
        for h in sorted(rows, reverse=True):
            row, y = rows[h]
            state[h] = (y - sum(v * state[k] for k, v in row.items())) % 13
        yield state


def signature(m):
    # 表1の第1列初期値が13になるように共通順位をずらす。
    shift = NUM(m["b"][0]) - 13
    a = int(m["rule"]) if m["rule"].isdigit() else 1
    b = tuple(
        (NUM(z) - (a if h == "1" else 1) * shift) % 26 for z, h in zip(m["b"], m["mask"], strict=True)
    )
    order = tuple(
        (m["alphabet"][0].index(x) + shift) % 26
        for x in sorted(set(PUBLIC.values()) | set(m["rule"] if a == 1 else ""))
    )
    return (m["mask"], m["rule"], b, tuple(map(NUM, m["d"])), order)


def reference():
    """実物は公開文字ごとの順位 X も直接未知数にした別の方程式で再列挙。"""
    known = PUBLIC | {42: PUBLIC[32], 43: PUBLIC[33]}
    q = [(NUM(z) + i + 1) % 2 for i, z in enumerate(CT)]
    parity = {x: q[i] for i, x in known.items()}
    pairs = [
        (i, j) for i, j in combinations(range(0, len(CT) - 1, 2), 2) if CT[i : i + 2] == CT[j : j + 2]
    ]
    links = [(i + k, j + k) for i, j in pairs for k in range(2) if i + k not in known]
    # H191 より6、7列が同じ表は不可。交換でSが動かないならNとTは交換必須。
    rules = [str(a) for a in range(3, 26, 2) if a != 13] + ["NT"]
    rules += ["".join(sorted("S" + z)) for z, p in parity.items() if p == parity["S"] and z != "S"]
    rules += ["S" + SPARE[0]]
    accepted = set()
    for rule in rules:
        swap = rule.isalpha()
        factor = 1 if swap else int(rule)
        x, y = rule if swap else ("", "")
        names = sorted(set(known.values()) | ({x, y} if swap else set()))
        ids = {z: j + 18 for j, z in enumerate(names)}
        bits = parity | {SPARE[0]: parity["S"]}
        for mask_int in range(1, 256):
            mask = f"{mask_int:09b}"
            if mask[5] == mask[6]:
                continue
            second = [mask[i % 9] == "1" for i in range(len(CT))]

            def anchor(rows, i, z, second=second, swap=swap, x=x, y=y, ids=ids, factor=factor):
                if second[i] and swap:
                    z = {x: y, y: x}.get(z, z)
                return rows_add(
                    rows,
                    {i % 9: 1, i % 9 + 9: i // 9, ids[z]: factor if second[i] else 1},
                    NUM(CT[i]),
                )

            init = {0: ({}, 0)}
            if not all(anchor(init, i, z) for i, z in known.items()):
                continue
            systems = [init]
            for i, j in links:
                updated = []
                for rows in systems:
                    co = {}
                    target = 0
                    for t, sgn in ((i, 1), (j, -1)):
                        scale = sgn * pow(factor if second[t] else 1, -1, 13)
                        target += scale * NUM(CT[t])
                        co[t % 9] = co.get(t % 9, 0) + scale
                        co[t % 9 + 9] = co.get(t % 9 + 9, 0) + scale * (t // 9)
                    if rows_add(r := rows.copy(), co, target):
                        updated.append(r)
                    if swap and second[i] != second[j] and q[i] == bits[x]:
                        for z in (x, y):
                            if anchor(r := rows.copy(), i, z) and anchor(r, j, z):
                                updated.append(r)
                systems = updated
            for rows in systems:
                for state in solutions(rows, 18 + len(names)):

                    def lift(j, p, state=state):
                        return next(v for v in range(p, 26, 2) if v % 13 == state[j])

                    order = {z: lift(j, bits[z]) for z, j in ids.items()}
                    if len(set(order.values())) != len(names):
                        continue
                    b = tuple(lift(j, (j + 1) % 2) for j in range(9))
                    d = tuple(lift(j + 9, 1) for j in range(9))
                    ranks = []
                    trans = {order[x]: order[y], order[y]: order[x]} if swap else {}
                    for i, z in enumerate(CT):
                        r = (NUM(z) - b[i % 9] - (i // 9) * d[i % 9]) % 26
                        ranks.append(trans.get(r, (r * pow(factor, -1, 26)) % 26) if second[i] else r)
                    if any(ranks[i] != ranks[j] for i, j in links):
                        continue
                    if len(set(zip(ranks[:-1:2], ranks[1::2], strict=True))) != 48 - len(pairs):
                        continue
                    accepted.add((mask, rule, b, d, tuple(order.values())))
    return accepted


def verify(m, case):
    text = check(case["cipher"], m, case, set(m["d"]) <= set("BDXZ"))
    if m["rule"].isalpha():
        x, y = m["rule"]
        assert (x in m["odd"]) == (y in m["odd"])
        assert m["alphabet"][0].translate(str.maketrans(x + y, y + x)) == m["alphabet"][1]
    else:
        a = int(m["rule"])
        assert all(m["alphabet"][-1].index(z) == a * i % 26 for i, z in enumerate(m["alphabet"][0]))
    assert text[44:46] == text[92:94]


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    cases = data["cases"]
    assert cases["real"]["cipher"] == CT
    actual = set()
    for name, case in cases.items():
        if name.endswith("_shuffle"):
            assert Counter(case["cipher"]) == Counter(cases[name[:-8]]["cipher"])
        for kind in ("affine", "swap"):
            group = case[kind]
            assert group["stats"]["cut"] == 0 and group["early"]["stats"]["cut"] == 0
            for m in group["samples"]:
                verify(m, case)
                if name == "real":
                    s = signature(m)
                    assert s not in actual
                    actual.add(s)
            for scope in ("all", "small"):
                info = group[scope]
                texts = [
                    m["pt"]
                    for m in group["samples"]
                    if scope == "all" or all(NUM(z) in (1, 3, 23, 25) for z in m["d"])
                ]
                assert len(texts) == info["count"]
                if not texts:
                    continue
                for i in set(range(97)) - set(PUBLIC):
                    names = {t[i] for t in texts}
                    if names.intersection(SPARE):
                        names.update(SPARE)
                    assert sorted(names) == list(info["sites"][str(i + 1)])
                choices = set()
                for t in texts:
                    x, y = t[44:46]
                    for a in SPARE if x in SPARE else x:
                        for b in SPARE if y in SPARE else y:
                            if (x == y) == (a == b):
                                choices.add(a + b)
                assert sorted(choices) == info["pairs"]
                assert sorted({t[45] == t[77] for t in texts}) == info["equal46_78"]
    for name, key in data["truth"].items():
        case = cases[name]
        verify(key, case)
        models = case["swap" if name == "swap" else "affine"]["samples"]
        assert signature(key) in {signature(m) for m in models}
    expected = reference()
    assert expected == actual, (
        len(expected),
        len(expected - actual),
        len(actual - expected),
    )
    print("independent", len(expected), "reencrypted", STATS["original"])


if __name__ == "__main__":
    main()
