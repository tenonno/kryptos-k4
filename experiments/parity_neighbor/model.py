"""H277　群を保存する隣接刻字フィードバックの鍵を数える。"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import perm
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FRONT, BACK = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
N = len(CT)
SEED = 27713
U = [i for i in range(N) if i not in PUBLIC]
MODES = tuple(".".join(t) for t in product(("L", "R"), ("z", "raw", "norm"), ("shift", "table")))
PREFIXES = ("base", "THE", "A", "AND A", "I FOUND A", "NDA", "X", "A NEW", "MY")
FALL = [perm(13, k) for k in range(14)]


def pins(name):
    w = "" if name == "base" else name.replace(" ", "")
    return PUBLIC | dict(enumerate(w, min(BACK) - len(w)))


def context(v, i, group):
    if group == "z":
        return v % 13
    if group == "raw":
        return v
    return (v + 13 * (i + 1)) % 26


def walk(direction):
    return range(N) if direction == "L" else range(N - 1, -1, -1)


def row_count(group):
    return 14 if group == "z" else 27


def complete(mapping, letters):
    free = iter(sorted(set(letters) - set(mapping.values())))
    return "".join(mapping[j] if j in mapping else next(free) for j in range(13))


def alphabets(labels):
    free = iter(x for x in AZ if x not in labels)
    out = []
    for q in range(2):
        fixed = [x for x in AZ if labels.get(x) == q]
        out.append("".join(fixed) + "".join(next(free) for _ in range(13 - len(fixed))))
    return out


def shift_mask(a, d):
    return ((a << d) | (a >> (13 - d))) & 8191


def place(parts, labels, want):
    # 各連結成分は共通の平行移動だけ自由。平文字1字の成分を最後にまとめる。
    big = []
    small = []
    for pt, ctx in parts:
        masks = [0, 0]
        for x, r in pt.items():
            q = labels[x]
            if masks[q] >> r & 1:
                return 0, None
            masks[q] |= 1 << r
        if len(pt) == 1:
            small.append((pt, ctx))
        else:
            big.append((masks, pt, ctx))
    big.sort(key=lambda v: -len(v[1]))
    choices = [[(shift_mask(a, d), shift_mask(b, d)) for d in range(13)] for (a, b), _, _ in big]
    counts = [sum(v == q for v in labels.values()) for q in range(2)]
    singles = [sum(labels[next(iter(p))] == q for p, _ in small) for q in range(2)]
    factor = 1
    for n, m in zip(counts, singles, strict=True):
        factor *= perm(13 - n + m, m)

    @lru_cache(None)
    def search(k, a, b):
        if k == len(choices):
            return 1
        return sum(search(k + 1, a | x, b | y) for x, y in choices[k] if not (a & x or b & y))

    if big:
        a, b = choices[0][0]
        val = 13 * search(1, a, b) * factor
    else:
        val = factor
    if not want or not val:
        search.cache_clear()
        return val, None
    a = b = 0
    placed = []
    for k, (_, p, c) in enumerate(big):
        for d, (x, y) in enumerate(choices[k]):
            if not (a & x or b & y) and search(k + 1, a | x, b | y):
                a |= x
                b |= y
                placed.append((p, c, d))
                break
        else:
            raise AssertionError
    search.cache_clear()
    used = [a, b]
    for p, c in small:
        letter, r = next(iter(p.items()))
        q = labels[letter]
        j = next(j for j in range(13) if not used[q] >> j & 1)
        used[q] |= 1 << j
        placed.append((p, c, (j - r) % 13))
    return val, placed


def shifts(obs, labels, groups, rows, want):
    # r(x) - v(h) = z、ただし v(h) = -k(h)。閉路で矛盾があれば不成立。
    graph = defaultdict(list)
    for x, h, _, z in obs:
        graph[x].append((h, -z))
        graph[h].append((x, z))
    parts = []
    known = set()
    for x in labels:
        if x in known:
            continue
        potentials = {x: 0}
        stack = [x]
        while stack:
            u = stack.pop()
            for v, d in graph[u]:
                w = (potentials[u] + d) % 13
                if v in potentials:
                    if potentials[v] != w:
                        return 0, 1, None
                else:
                    potentials[v] = w
                    stack.append(v)
        p = {k: r for k, r in potentials.items() if isinstance(k, str)}
        c = {k: r for k, r in potentials.items() if isinstance(k, int)}
        known.update(p)
        parts.append((p, c))
    count, placed = place(parts, labels, want)
    denom = 13 ** (len(graph) - len(labels))
    for q in range(2):
        denom *= FALL[sum(b == q for b in labels.values())]
    if not placed:
        return count, denom, None
    r = [{}, {}]
    key = [0] * rows
    for p, c, d in placed:
        for x, n in p.items():
            r[labels[x]][(n + d) % 13] = x
        for h, n in c.items():
            key[h] = (-n - d) % 13
    return count, denom, {"ranks": [complete(r[q], groups[q]) for q in range(2)], "k": key}


def tables(obs, groups, rows, want):
    f = {}
    back = {}
    denom = 1
    for x, h, q, z in obs:
        if back.setdefault((h, x), z) != z:
            return 0, 1, None
        t = f.setdefault((h, q), {})
        if z in t:
            if t[z] != x:
                return 0, 1, None
        else:
            denom *= 13 - len(t)
            t[z] = x
    key = None
    if want:
        key = {
            "tables": [[complete(f.get((h, q), {}), groups[q]) for q in range(2)] for h in range(rows)]
        }
    return 1, denom, key


@dataclass
class Result:
    ways: int
    total: int
    key: dict | None

    def ratio(self, n):
        return Fraction(self.ways * 13**n, self.total)


class Model:
    def __init__(self, code, mode):
        self.direction, self.group, self.form = mode.split(".")
        self.mode = mode
        self.code = code
        self.rows = row_count(self.group)
        self.state = [None] * N
        prev = self.rows - 1
        for i in walk(self.direction):
            v = AZ.index(code[i])
            self.state[i] = (prev, (v + i + 1) % 2, v % 13)
            prev = context(v, i, self.group)

    def solve(self, given, want=False):
        labels = {}
        obs = []
        for i, x in given.items():
            h, q, z = self.state[i]
            if labels.setdefault(x, q) != q:
                return Result(0, 1, None)
            obs.append((x, h, q, z))
        if max(sum(b == q for b in labels.values()) for q in range(2)) > 13:
            return Result(0, 1, None)
        groups = alphabets(labels) if want else None
        if self.form == "shift":
            a, b, key = shifts(obs, labels, groups, self.rows, want)
        else:
            a, b, key = tables(obs, groups, self.rows, want)
        if key is not None:
            key["mode"] = self.mode
            key["initial"] = self.rows - 1
            key["pt"] = self.decode(key)
        return Result(a, b, key)

    def decode(self, key):
        if self.form == "table":
            return "".join(key["tables"][h][q][z] for h, q, z in self.state)
        return "".join(key["ranks"][q][(z - key["k"][h]) % 13] for h, q, z in self.state)

    def minimal(self, given):
        assert not self.solve(given).ways
        small = given.copy()
        for i in sorted(given):
            trial = {j: x for j, x in small.items() if j != i}
            if not self.solve(trial).ways:
                small = trial
        return sorted(i + 1 for i in small)
