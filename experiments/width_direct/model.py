"""H252 二つの区切りの二字組が各々一対一になる条件を保つ。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from k4.data import CRIB_CHARS as P
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
N, Q = len(CT), len(AZ)
SEED = 25246
START = {"first": (0,), "second": (1,), "both": (0, 1)}
U = [i for i in range(N) if i not in P]
FRONT, HELD = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
CENTER = tuple(range(40, 46))
FULL = frozenset(range(Q))


def save(file, data):
    raw = json.dumps(data, separators=(",", ":")).encode()
    (HERE / file).write_bytes(gzip.compress(raw, mtime=0) if file.endswith(".gz") else raw + b"\n")


def union(code, mode):
    labels = list(range(Q, Q + N))
    firsts = []
    for s in START[mode]:
        seen = {}
        for i in range(s, N - 1, 2):
            if (j := seen.setdefault(code[i : i + 2], i)) == i:
                firsts.append(i)
                continue
            for d in (0, 1):
                x, y = sorted((labels[i + d], labels[j + d]))
                if x != y:
                    labels[:] = [x if z == y else z for z in labels]
    return labels, firsts


def initialize(code, mode, pins):
    roots, firsts = union(code, mode)
    fixed = {}
    for i, letter in pins.items():
        if fixed.setdefault(roots[i], AZ.index(letter)) != AZ.index(letter):
            return None
    names = [fixed.get(x, x) for x in roots]
    edges = {(i % 2, names[i], names[i + 1]) for i in firsts}
    if len(edges) != len(firsts):
        return None
    return names, edges


def local_test(names, edges, positions):
    """各変数に文字を入れた時に、異なる刻字対が同じ対へ写るか。"""
    tags = {names[i] for i in positions if names[i] >= Q}
    fixed = {(s, x, y) for s, x, y in edges if x not in tags and y not in tags}
    changed = edges.difference(fixed)
    variables = [names[i] for i in positions]

    def test(text):
        forced = {}
        for t, x in zip(variables, text, strict=True):
            if (t if t < Q else forced.setdefault(t, x)) != x:
                return False
        updated = set()
        for s, x, y in changed:
            z = (s, forced.get(x, x), forced.get(y, y))
            if z in updated or z in fixed:
                return False
            updated.add(z)
        return True

    return test


class Restrictions:
    """1変数と2変数だけで確定する衝突を全て抽出する。"""

    def __init__(self, names, edges):
        self.names = names
        self.edges = edges
        self.allowed = {x: set(FULL) if x >= Q else {x} for x in names}
        self.different = set()
        self.blocked = defaultdict(set)
        for start in (0, 1):
            table = [(x, y) for s, x, y in edges if s == start]
            for (x, y), (u, v) in combinations(table, 2):
                if x != u and max(x, u) < Q or y != v and max(y, v) < Q:
                    continue
                if x == u or y == v:
                    # 片端は同じ値。反対側が違う値でなければならない。
                    a, b = sorted((y, v) if x == u else (x, u))
                    assert a != b and b >= Q
                    if a < Q:
                        self.allowed[b].discard(a)
                    else:
                        self.different.add((a, b))
                    continue
                # 両端の衝突を各1変数の指定で生じさせられる場合。
                a, i = sorted((x, u))
                b, j = sorted((y, v))
                if a < Q and b < Q:
                    self.blocked[i, j].add((a, b))
                    self.blocked[j, i].add((b, a))

    def letters(self, pos):
        return "".join(AZ[j] for j in sorted(self.allowed[self.names[pos]]))

    def rows(self, i, j):
        x, y = self.names[i], self.names[j]
        first = self.allowed[x]
        second = self.allowed[y]
        distinct = tuple(sorted((x, y))) in self.different
        banned = self.blocked.get((x, y), set())
        return [
            "".join(
                AZ[b]
                for b in sorted(second)
                if not (x == y and a != b or distinct and a == b or (a, b) in banned)
            )
            if a in first
            else ""
            for a in range(Q)
        ]


def palette(names, edges, core, count, rng, randomize=False, collapse=True):
    """公開と指定を同じ印 -1 にしても残る異なる記号対を、色で区別する。"""
    marks = {x: -1 if collapse and (x < Q or x in core) else x for x in names}
    patterns = {(s, marks[x], marks[y]) for s, x, y in edges}
    adjacent = {v: [] for v in sorted(set(marks.values())) if v >= Q}
    for s, x, y in sorted(patterns):
        if x >= Q:
            adjacent[x].append((s, 0, y))
        if y >= Q:
            adjacent[y].append((s, 1, x))
    order = list(adjacent)
    rng.shuffle(order)
    order.sort(key=lambda v: -len(adjacent[v]))
    active = set(patterns)
    remaining = list(range(count))
    use = Counter()
    assigned = {}
    for v in order:
        left = [(s, assigned.get(y, y)) for s, d, y in adjacent[v] if not d]
        right = [(s, assigned.get(x, x)) for s, d, x in adjacent[v] if d]
        # 一つの変数は位置の偶奇が同じ。同じ区切りでは必ず同じ側にある。
        if randomize:
            rng.shuffle(remaining)
        else:
            remaining.sort(key=use.__getitem__)
        for color in remaining:
            if any((s, color, y) in active for s, y in left) or any(
                (s, x, color) in active for s, x in right
            ):
                continue
            for s, y in left:
                active.remove((s, v, y))
                active.add((s, color, y))
            for s, x in right:
                active.remove((s, x, v))
                active.add((s, x, color))
            assigned[v] = color
            use[color] += 1
            break
        else:
            return None
    assert len(active) == len(patterns)
    return assigned


def certificate(core, model, rng, tries=256):
    unused = sorted(FULL.difference(model.names))
    reserved = len(core)
    for _ in range(tries):
        colors = palette(model.names, model.edges, core, len(unused) - reserved, rng)
        if colors is not None:
            targets = dict(zip(core, unused[:reserved], strict=True))
            assignment = {x: unused[reserved + i] for x, i in colors.items()} | targets
            return "".join(AZ[assignment.get(x, x)] for x in model.names)
    return None


def tables(plain, code, mode, pins=P):
    """二字組の鍵は平文対を標準順に並べ、対応する刻字対を連結して保持する。"""
    assert all(plain[i] == v for i, v in pins.items()) and len(code) == len(plain) == N
    if pins is P:
        assert check_cribs(plain) == (len(P), len(P))
    result = []
    for side in START[mode]:
        table = {}
        for i in range(side, N - 1, 2):
            assert table.setdefault(plain[i : i + 2], code[i : i + 2]) == code[i : i + 2]
        assert len(set(table.values())) == len(table)
        single = 0 if side else N - 1
        result.append(
            {
                "start": side + 1,
                "pairs": "".join(table[k] for k in sorted(table)),
                "single": plain[single] + code[single],
            }
        )
    return result
