"""H277 検算。平文字の差だけから組数を数え、記録した鍵を順に使って再暗号化。"""

import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import perm, prod

from experiments.parity_neighbor.model import HERE, MODES, Model
from experiments.parity_neighbor.run import summarize
from k4.data import CRIB_CHARS as P
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as ABC

N = len(CT)
PARTS = [dict(enumerate(x, k)) for k, x in sorted(CRIBS.items())] + [P]
TAGS = ("front", "back", "base")


def targets(tag):
    if tag in TAGS:
        return PARTS[TAGS.index(tag)]
    letters = tag.replace(" ", "")
    return P | dict(enumerate(letters, max(CRIBS) - len(letters)))


def normalized(c, i):
    # 奇数位置だけ ROT13。出力の標準順の偶奇がそのまま平文字の群。
    return (c + 13) % 26 if i % 2 == 0 else c


def at(c, i, kind):
    return {"z": c % 13, "norm": normalized(c, i), "raw": c}[kind]


def facts(code, mode):
    side, kind, form = mode.split(".")
    delta = -1 if side == "L" else 1
    out = []
    for i, v in enumerate(code):
        j = i + delta
        h = at(ABC.index(code[j]), j, kind) if 0 <= j < N else (13 if kind == "z" else 26)
        y = normalized(ABC.index(v), i)
        out.append((h, y % 2, y % 13))
    return form, out


def encode(key, code, given):
    side, kind, form = key["mode"].split(".")
    rows = 14 if kind == "z" else 27
    assert key["initial"] == rows - 1
    pt = key["pt"]
    assert len(pt) == N and all(pt[i] == x for i, x in given.items())
    if set(P) <= set(given):
        assert check_cribs(pt) == (24, 24)
    if form == "shift":
        assert len(key["k"]) == rows and all(0 <= k < 13 for k in key["k"])
        # 1行ごとに表を実際に回す。
        grid = [[s[-d:] + s[:-d] if d else s for s in key["ranks"]] for d in key["k"]]
    else:
        grid = key["tables"]
    assert len(grid) == rows
    groups = list(map(set, grid[0]))
    assert groups[0] | groups[1] == set(ABC) and not groups[0] & groups[1]
    table = []
    for row in grid:
        assert list(map(set, row)) == groups and [len(s) for s in row] == [13, 13]
        table.append({row[v % 2][v % 13]: v for v in range(26)})
        assert len(table[-1]) == 26
    order = list(range(N))
    if side == "R":
        order.reverse()
    result = [None] * N
    h = rows - 1
    for i in order:
        c = normalized(table[h][pt[i]], i)
        result[i] = ABC[c]
        h = at(c, i, kind)
    assert "".join(result) == code


def count(spec, given, first=False):
    # 同じ h の2式を引き、送りを消す。平文字の順位の差は mod 13 で固定。
    form, obs = spec
    q = {}
    cells = defaultdict(set)
    bucket = defaultdict(list)
    for i, x in given.items():
        h, g, z = obs[i]
        if q.setdefault(x, g) != g:
            return Fraction()
        cells[h, g].add((x, z))
        bucket[h].append((x, z))
    n = [sum(b == g for b in q.values()) for g in (0, 1)]
    if max(n) > 13:
        return Fraction()
    if form == "table":
        for row in cells.values():
            if len({x for x, _ in row}) != len(row) or len({z for _, z in row}) != len(row):
                return Fraction()
        return Fraction(13 ** len(given), prod(perm(13, len(row)) for row in cells.values()))

    adj = defaultdict(set)
    for row in bucket.values():
        for (x, a), (y, b) in product(row, repeat=2):
            if x == y:
                if a != b:
                    return Fraction()
            else:
                adj[x].add((y, (b - a) % 13))
    # 不等制約は同じ群の中だけ。順位差のない単独文字は最後に残る座席に並べる。
    active = sorted(adj, key=lambda x: -len(adj[x]))
    used = [set(), set()]
    assignment = {}

    def search():
        if len(assignment) == len(active):
            return 1
        x = next(x for x in active if x not in assignment)
        total = 0
        for a in range(13):
            if a in used[q[x]]:
                continue
            tree = [(x, a)]
            changed = []
            valid = True
            while tree:
                u, v = tree.pop()
                if u in assignment:
                    if assignment[u] != v:
                        valid = False
                        break
                elif v in used[q[u]]:
                    valid = False
                    break
                else:
                    changed.append(u)
                    assignment[u] = v
                    used[q[u]].add(v)
                    tree.extend((y, (v + d) % 13) for y, d in adj[u])
            if valid:
                total += search()
            for u in changed:
                used[q[u]].remove(assignment.pop(u))
            if total and first:
                break
        return total

    numerator = search()
    den = 13 ** len(bucket)
    for g in (0, 1):
        den *= perm(13, sum(q[x] == g for x in active))
    return Fraction(numerator * 13 ** len(given), den)


def same_pairs(code):
    by = defaultdict(list)
    for i in range(N - 1):
        by[i % 2, code[i : i + 2]].append(i)
    return {k: v for k, v in by.items() if len(v) > 1}


def check_trial(row):
    ans = [[count(facts(row["code"], m), g) for m in MODES] for g in PARTS]
    assert ans == [[Fraction(*v) for v in line] for line in row["R"]]
    a, b, c = map(sum, ans)
    pred = [c / t if t else Fraction() for t in (a, b)]
    assert pred == [Fraction(*v) for v in row["predict"]]
    assert min(pred) == Fraction(*row["score"])


def check_actual(data, result):
    total = 0
    queries = 0
    for mode, info in result["details"].items():
        spec = facts(CT, mode)
        for name, key in data["keys"][mode].items():
            assert key["mode"] == mode
            encode(key, CT, targets(name))
            total += 1
        for tag, r in info["cases"].items():
            g = targets(tag)
            if "conflict" in r:
                bad = {i - 1: g[i - 1] for i in r["conflict"]}
                assert not count(spec, bad, True)
                assert all(count(spec, {j: x for j, x in bad.items() if j != i}, True) for i in bad)
            else:
                assert count(spec, g) == Fraction(13 ** len(g) * r["ways"], r["total"])
        # 二つ目の計算法でも、公開語と全ての追加指定から各位置を判定する。
        for tag, key in data["keys"][mode].items():
            g = targets(tag)
            forced = {}
            for i in range(N):
                if i in g:
                    continue
                chosen = key["pt"][i]
                if tag == "base":
                    names = "".join(x for x in ABC if count(spec, g | {i: x}, True))
                    assert names == info["allowed"][str(i + 1)]
                    queries += 26
                    only = len(names) == 1
                else:
                    only = True
                    for x in ABC:
                        if x == chosen:
                            continue
                        queries += 1
                        if count(spec, g | {i: x}, True):
                            only = False
                            break
                if only:
                    forced[str(i + 1)] = chosen
            expected = info[tag] if tag in ("front", "back") else info["cases"][tag]["forced"]
            assert forced == expected
        if "allowed" in info:
            # 同じ状態であることの定義を確かめる。
            grouped = defaultdict(list)
            for i, cell in enumerate(spec[1]):
                grouped[cell].append(i + 1)
            assert [v for v in grouped.values() if len(v) > 1] == info["same_state"]
    return total, queries


def direct():
    # 使用する順位が最大3字だけなら、それぞれ13通りを独立に全列挙できる。
    cases = 0
    for mode in MODES:
        if not mode.endswith("shift"):
            continue
        spec = facts(CT, mode)
        for sites in [(24, 33, 66), (31, 65), (27, 72), (29, 32, 63), (24, 28, 66), (22, 23, 24)]:
            g = {j - 1: P.get(j - 1, "A") for j in sites}
            labels = sorted(set(g.values()))
            q = {x: spec[1][i][1] for i, x in g.items()}
            ok = total = 0
            for vals in product(range(13), repeat=len(labels)):
                if len({(q[x], v) for x, v in zip(labels, vals, strict=True)}) != len(labels):
                    continue
                total += 1
                r = dict(zip(labels, vals, strict=True))
                shifts = {(spec[1][i][0], (spec[1][i][2] - r[x]) % 13) for i, x in g.items()}
                ok += len(shifts) == len({h for h, _ in shifts})
            h = len({spec[1][i][0] for i in g})
            val = Fraction((13 ** len(g)) * ok, total * 13**h)
            assert val == count(spec, g) == Model(CT, mode).solve(g).ratio(len(g))
            cases += 1
    return cases


def main():
    with gzip.open(HERE / "trials.json.gz", "rt") as f:
        data = json.load(f)
    result = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    assert data["real"]["actual"]["code"] == CT
    assert Counter(p["true"]["mode"] for p in data["plants"]) == {m: 3 for m in MODES}
    assert list(MODES) == result["modes"]
    n = 0
    for group in [data["real"], *data["plants"]]:
        code = group["actual"]["code"]
        check_trial(group["actual"])
        n += 1
        if "true" in group:
            encode(group["true"], code, P)
            j = MODES.index(group["true"]["mode"])
            assert group["actual"]["R"][2][j][0] > 0
        for k in ("parity", "matched"):
            seen = set()
            for y in group[k]:
                c = y["code"]
                assert c != code and c not in seen and sorted(c) == sorted(code)
                seen.add(c)
                assert all((ord(a) - ord(b)) % 2 == 0 for a, b in zip(c, code, strict=True))
                if k == "matched":
                    assert same_pairs(code) == same_pairs(c)
                check_trial(y)
                n += 1
    assert n == 1307
    assert summarize(data) == {**{k: v for k, v in result.items() if k != "details"}, "modes": MODES}
    print("全計数の照合", n, flush=True)
    keys, queries = check_actual(data, result)
    out = {
        "inputs": n,
        "exact_ratios": n * 3 * len(MODES),
        "plants": len(data["plants"]),
        "actual_keys": keys,
        "position_tests": queries,
        "direct": direct(),
    }
    print(out)
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
