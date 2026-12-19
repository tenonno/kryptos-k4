"""H240　位置間の差と独立な行基本変形から除外・強制を確認し、保存例を再暗号化する。"""

import json
from collections import Counter, defaultdict
from itertools import combinations, product
from math import gcd
from pathlib import Path

from experiments.position45_alphabets.run import alphabets
from experiments.width_linked_digraph.verify import check_digraph, infer
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FRONT, HELD = [dict(enumerate(t, j)) for j, t in sorted(CRIBS.items())]
POS = range(len(CT))
COUNTS = Counter()
RANGE = 24
EASY = {"STD": AZ, "KRYPTOS": KP}


def tint(c, i):
    return (i + 1 + AZ.index(c[i])) & 1


def echoes(c):
    for s in (0, 1):
        for i, j in combinations(range(s, 96, 2), 2):
            if c[i : i + 2] == c[j : j + 2]:
                yield i, j
                yield i + 1, j + 1


def reencrypt(c, known, w, x=None, y=None):
    assert w["first_phase"] == 1 and w["direction"] == "forward"
    pt = w["pt"]
    assert len(pt) == 97 and all(pt[i] == a for i, a in known.items())
    if known == PUBLIC:
        assert check_cribs(pt) == (24, 24)
    if x:
        assert w["x"] == x
    if y:
        assert w["y"] == y
    assert sorted(w["x"]) == sorted(w["y"]) == list(AZ)
    assert len(w["k"]) == RANGE and all(0 <= k < 26 for k in w["k"])
    tableau = []
    for d in range(26):
        line = w["y"][d:] + w["y"][:d]
        row = dict(zip(w["x"], line, strict=True))
        assert sorted(row.values()) == list(AZ)
        tableau.append(row)
    assert all({r[a] for r in tableau} == set(AZ) for a in AZ)
    result = [tableau[k] for k in w["k"]] * 5
    assert "".join(result[i][a] for i, a in enumerate(pt)) == c
    odd = set(w["odd"])
    assert len(odd) == 13 and odd <= set(AZ)
    assert all((a in odd) == tint(c, i) for i, a in enumerate(pt))
    assert all(check_digraph(w, pt, c, s) for s in (0, 1))
    COUNTS["keys"] += 1


def matrix(rows, p):
    """全行を消去し、支点の列番号と行を返す。"""
    a = [[v % p for v in row] for row in rows]
    if not a:
        return {}
    out = {}
    for j in range(len(a[0])):
        h = len(out)
        r = next((i for i in range(h, len(a)) if a[i][j]), None)
        if r is None:
            continue
        a[r], a[h] = a[h], a[r]
        a[h] = [(x * pow(a[h][j], -1, p)) % p for x in a[h]]
        for k in range(len(a)):
            if k != h and a[k][j]:
                a[k] = [(x - a[k][j] * y) % p for x, y in zip(a[k], a[h])]
        out[j] = h
    return {j: a[h] for j, h in out.items()}


def subtract(u, v):
    return [x - y for x, y in zip(u, v, strict=True)]


def equations(c, known, shared):
    # Y の26変数、k の24変数だけで表す。平文番号を消去する。
    basis = [[int(i == j) for j in range(50)] for i in range(50)]
    observed = [subtract(basis[AZ.index(c[i])], basis[26 + i % 24]) for i in POS]
    rows = [subtract(observed[i], observed[j]) for i, j in echoes(c)]
    if shared:
        rows.extend(subtract(observed[i], basis[AZ.index(x)]) for i, x in known.items())
    else:
        rows.extend(
            subtract(observed[i], observed[j]) for i, j in combinations(known, 2) if known[i] == known[j]
        )
    return rows, basis, observed


def factors(rows, vecs):
    result = []
    for p in (2, 13):
        pivots = matrix(rows, p)
        projections = []
        for vector in vecs:
            v = vector[:]
            for j, r in pivots.items():
                if v[j]:
                    v = [(x - v[j] * y) % p for x, y in zip(v, r)]
            projections.append(tuple(z % p for z in v))
        result.append(projections)
    return list(zip(*result, strict=True))


def common_impossible(c, known, row):
    rows, basis, _ = equations(c, known, True)
    if row["how"] == "linear":
        assert len(set(factors(rows, basis[:26]))) < 26
        return
    # 保存した座標系が全線形解を表すか両方の素数で独立に判定する。
    cert = row["certificate"]
    rows.append(basis[AZ.index(cert["origin"])])
    f = cert["basis"]
    dim = len(f[0])
    assert len(f) == 50 and all(len(v) == dim for v in f)
    for p in (2, 13):
        assert len(matrix(rows, p)) + dim == 50 and len(matrix(f, p)) == dim
        assert all(sum(a * b for a, b in zip(col, r)) % p == 0 for col in zip(*f) for r in rows)
    assert any(
        gcd(f[26 + i % 24][0], 26) == 1 and not any(f[26 + i % 24][1:]) and c[i] != x
        for i, x in known.items()
    )
    # 第1自由変数は非零なので単元倍で1・2・13のいずれかにできる。
    decoded = [subtract(f[AZ.index(c[i])], f[26 + i % 24]) for i in POS]
    checks = [set() for _ in range(dim)]

    def forbid(v):
        terms = tuple((j, x % 26) for j, x in enumerate(v) if x % 26)
        assert terms
        checks[terms[-1][0]].add(terms)

    for a, b in combinations(f[:26], 2):
        forbid(subtract(a, b))
    for i, j in combinations(POS, 2):
        if tint(c, i) != tint(c, j):
            forbid(subtract(decoded[i], decoded[j]))
    visits = 0

    def walk(g):
        nonlocal visits
        if len(g) == dim:
            q = [sum(a * b for a, b in zip(v, g)) % 26 for v in decoded]
            if any(len({q[i] for i in POS if tint(c, i) == s}) > 13 for s in (0, 1)):
                return
            assert any(
                q[i : i + 2] == q[j : j + 2] and c[i : i + 2] != c[j : j + 2]
                for s in (0, 1)
                for i, j in combinations(range(s, 96, 2), 2)
            )
            return
        allowed = {1, 2, 13} if not g else set(range(26))
        for terms in checks[len(g)]:
            coef = terms[-1][1]
            rem = sum(g[j] * k for j, k in terms[:-1])
            allowed = {v for v in allowed if (rem + v * coef) % 26}
            if not allowed:
                break
        for v in allowed:
            visits += 1
            walk([*g, v])

    walk([])
    COUNTS["basis_prefixes"] += visits


def coordinates(c, known, y, x):
    # 97個の平文番号を頂点に、同じ位相の番号差と同じ文字の等号を足す。
    graph = defaultdict(list)

    def join(i, j, d):
        graph[i].append((j, d))
        graph[j].append((i, -d))

    for i in range(24, 97):
        join(i - 24, i, y.index(c[i]) - y.index(c[i - 24]))
    for i, j in echoes(c):
        join(i, j, 0)
    for i, j in combinations(known, 2):
        if known[i] == known[j]:
            join(i, j, 0)
    base = {}
    answer = {}
    comps = []
    for a in POS:
        if a in base:
            continue
        base[a] = 0
        todo = [a]
        comp = []
        while todo:
            i = todo.pop()
            comp.append(i)
            for j, d in graph[i]:
                u = (base[i] + d) % 26
                if j not in base:
                    base[j] = u
                    todo.append(j)
                if base[j] != u:
                    return None
        names = {}
        tags = {}
        for i in comp:
            v = base[i]
            if i in known and names.setdefault(v, known[i]) != known[i]:
                return None
            if tags.setdefault(v, tint(c, i)) != tint(c, i):
                return None
        offsets = {(x.index(a) - v) % 26 for v, a in names.items()} if x else set()
        if len(offsets) > 1:
            return None
        for i in comp:
            if base[i] in names:
                answer[i] = names[base[i]]
            elif offsets:
                answer[i] = x[(base[i] + next(iter(offsets))) % 26]
        comps.append((comp, offsets))
    return answer, base, comps


def enumerate_fixed(c, known, x, coords, collect=None):
    # 独立の全探索。各成分の割当はまだ割り当てていない番号と干渉しないものに絞る。
    _, base, comps = coords
    comps.sort(key=lambda v: (-len(v[0]), v[0][0]))
    possible = []
    for h, (comp, offsets) in enumerate(comps):
        shifts = offsets or ([0] if not x and h == 0 else range(26))
        options = []
        for shift in shifts:
            ranks = {i: (base[i] + shift) % 26 for i in comp}
            labels = {v: known[i] for i, v in ranks.items() if i in known}
            tags = {v: tint(c, i) for i, v in ranks.items()}
            options.append((ranks, labels, tags))
        possible.append(options)
    result = None

    def visit(h, ranks, used, colors, seen):
        nonlocal result
        if h == len(comps):
            if collect is not None:
                collect(ranks, used)
            fixed = {i: (x[v] if x else used.get(v)) for i, v in ranks.items() if x or v in used}
            if result is None:
                result = fixed
            else:
                result = {i: a for i, a in fixed.items() if result.get(i) == a}
            return
        for part, labels, tags in possible[h]:
            if used.keys() & labels.keys() or any(colors.get(t, a) != a for t, a in tags.items()):
                continue
            both = colors | tags
            if max(Counter(both.values()).values()) > 13:
                continue
            next_ranks = ranks | part
            blocks = seen.copy()
            for j in {i + d for i in part for d in (-1, 0) if 0 <= i + d < 96}:
                if j not in next_ranks or j + 1 not in next_ranks:
                    continue
                code = next_ranks[j], next_ranks[j + 1], j % 2
                if blocks.setdefault(code, c[j : j + 2]) != c[j : j + 2]:
                    break
            else:
                visit(h + 1, next_ranks, used | labels, both, blocks)

    visit(0, {}, {}, {}, {})
    COUNTS["enumerations"] += 1
    return result


def check_calls(row, known, forced, witnesses):
    diff = {i + 1: a for i, a in forced.items() if i not in known}
    observed = {i: p[0] for i, p in enumerate(zip(*(w["pt"] for w in witnesses))) if len(set(p)) == 1}
    assert observed == forced
    assert diff == {int(k): v for k, v in row["fixed"].items()}
    if known == FRONT:
        for key, same in (("hits", True), ("misses", False)):
            assert row[key] == sorted(
                i + 1 for i, a in HELD.items() if i in forced and (a == forced[i]) == same
            )


def verify_tests(c, known, tests, save, tables, secret):
    def proofs(row, extra=None, x=None, y=None):
        assert row["status"] in ("yes", "no") and not row.get("pending_equal") and not row.get("pending")
        COUNTS[row["status"]] += 1
        witnesses = [save[j - 1] for j in row.get("refs", [])]
        assert bool(witnesses) == (row["status"] == "yes")
        for w in witnesses:
            reencrypt(c, known | (extra or {}), w, x, y)
        return witnesses

    free = tests["free"]
    examples = proofs(free)
    assert examples
    rows, _, obs = equations(c, known, False)
    classes = factors(rows, obs)
    assigned = {classes[i]: a for i, a in known.items()}
    fixed = {i: assigned[r] for i, r in enumerate(classes) if r in assigned}
    check_calls(free, known, fixed, examples)
    inferred = {(i + 1, j + 1) for i, j in combinations(POS, 2) if classes[i] == classes[j]}
    verified = {
        (i + 1, j + 1)
        for i, j in combinations(POS, 2)
        if all(w["pt"][i] == w["pt"][j] for w in examples)
    }
    assert set(map(tuple, free["equal"])) == inferred == verified
    if secret:
        assert all(secret["pt"][i] == a for i, a in fixed.items())
        assert all(secret["pt"][i - 1] == secret["pt"][j - 1] for i, j in inferred)
    common = tests["shared"]
    ex = proofs(common)
    if ex:
        assert all(w["x"] == w["y"] for w in ex)
    else:
        common_impossible(c, known, common)
        assert not secret or secret["x"] != secret["y"]
    assert set(tests["outputs"]) == tables.keys()
    assert set(tests["locked"]) == {a + "-" + b for a, b in product(EASY, repeat=2)}
    for name, row in (tests["outputs"] | tests["locked"]).items():
        if name in tables:
            x, y = None, tables[name]["output"]
        else:
            x, y = [EASY[t] for t in name.split("-")]
        keys = proofs(row, x=x, y=y)
        coords = coordinates(c, known, y, x)
        if coords is None:
            forced = None
        elif keys and len(coords[0]) == len(known) + len(row["fixed"]):
            forced = coords[0]
        else:
            forced = enumerate_fixed(c, known, x, coords)
        assert bool(keys) == (forced is not None)
        if keys:
            check_calls(row, known, forced, keys)
        if secret and y == secret["y"] and (not x or x == secret["x"]):
            assert forced and all(secret["pt"][i] == a for i, a in forced.items())
    if known == PUBLIC:
        assert set(tests["tests"]) == {"36I", "36O", "42N", "45IN", "45HA", "45RA"}
        for label, r in tests["tests"].items():
            extra = dict(enumerate(label[2:], int(label[:2]) - 1))
            if not proofs(r, extra):
                assert infer(c, 24, "latin_q", "both", known | extra) is None


def main():
    results = json.loads((HERE / "results.json").read_text("utf8"))
    saves = json.loads((HERE / "examples.json").read_text("utf8"))
    tables = results["tables"]
    assert tables == alphabets()
    cases = results["cases"]
    assert cases["actual"]["cipher"] == CT
    assert (
        cases.keys()
        == saves.keys()
        == {"actual", "output", "shared", "mix_actual", "mix_output", "mix_shared"}
    )
    for name, case in cases.items():
        secret = case["secret"]
        c = case["cipher"]
        if name.startswith("mix_"):
            src = cases[name[4:]]["cipher"]
            assert src != c and Counter(src) == Counter(c)
            assert all(tint(c, i) == tint(src, i) for i in POS)
            assert all(src[i] == c[i] for i in PUBLIC)
        if name in ("output", "shared"):
            reencrypt(c, PUBLIC, secret, x=AZ if name == "shared" else None, y=AZ)
            assert secret["pt"][37:39] == PUBLIC[67] + PUBLIC[26]
            assert set(echoes(CT)) <= set(echoes(c))
        before = COUNTS["keys"]
        for key, known in (("front", FRONT), ("all", PUBLIC)):
            verify_tests(c, known, case[key], saves[name], tables, secret)
        assert COUNTS["keys"] - before == len(saves[name])
        print(name, dict(COUNTS), flush=True)
    assert COUNTS["yes"] + COUNTS["no"] == 6 * (2 * (1 + 1 + 22 + 4) + 6)
    (HERE / "verification.json").write_text(json.dumps(dict(COUNTS), indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
