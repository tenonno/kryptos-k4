"""H241 検算。列内の実際の同一マスの集合を列挙し、成立例は表の回転で暗号化する。"""

from collections import Counter, defaultdict
from itertools import combinations, product

from k4.data import CRIB_CHARS as PIN
from k4.data import CRIBS, check_cribs
from k4.data import STD_ALPHABET as AZ

ALL = range(97)
TRAIN = dict(enumerate(CRIBS[min(CRIBS)], min(CRIBS)))
SLOTS = (range(0, 96, 2), range(1, 97, 2))
WORDS = ["".join(x) for x in product(AZ, repeat=2)]
QUERIES = {
    "36O": {35: "O"},
    "36I": {35: "I"},
    "78N": {77: "N"},
    "LAN": {39: "L", 40: "A", 41: "N"},
    "URP": {36: "U", 37: "R", 38: "P"},
    "OURPLANS": dict(zip(range(35, 43), "OURPLANS", strict=True)),
    "IO": {37: "I", 38: "O"},
    "both_L": {46: "L", 78: "L"},
}
REQUIREMENTS = {
    "joint": (3, 3),
    "first_plus": (3, 1),
    "second_plus": (3, 2),
    "repeat": (3, 0),
    "first": (1, 1),
    "second": (2, 2),
    "free": (0, 0),
}


def repeat_list(code):
    # 左端同士に加え右端同士も記録。3回以上の反復なら初回への対応を使う。
    out = []
    for starts in SLOTS:
        pairs = defaultdict(list)
        edges = []
        for i in starts:
            seq = pairs[code[i : i + 2]]
            if seq:
                edges.extend(((seq[0], i), (seq[0] + 1, i + 1)))
            seq.append(i)
        out.append(edges)
    return out


def admits(record, mode):
    q, name = mode.split("_", 1)
    e, b = REQUIREMENTS[name]
    if q[0] == "p" and len(record["odd"]) != 13:
        return False
    if q[1] == "3" and any(4 <= AZ.index(d) <= 22 for d in record["d"]):
        return False
    return (e | record["eq"]) == record["eq"] and (b | record["bij"]) == record["bij"]


def full_tables(plain, key):
    w = len(key["d"])
    stream = iter(key["B"])
    for j in range(w):
        used = sorted(set(plain[j::w]))
        table = {x: next(stream) for x in used}
        assert len(set(table.values())) == len(table)
        free = sorted(set(AZ) - set(table.values()))
        for x in AZ:
            if x not in table:
                name = next(
                    y for y in free if not key["odd"] or (AZ.index(y) + j + 1) % 2 == (x in key["odd"])
                )
                table[x] = name
                free.remove(name)
        yield "".join(table[x] for x in AZ)
    assert next(stream, None) is None


def rotate(code, pt, tables, d, odd):
    w = len(d)
    out = [""] * 97
    assert w == len(tables)
    if odd:
        assert len(odd) == len(set(odd)) == 13 and not set(odd) - set(AZ)
        assert all((v + w) % 2 == 0 for v in d)
    for j, table in enumerate(tables):
        assert "".join(sorted(table)) == AZ
        if odd:
            assert all((x in odd) == ((AZ.index(y) + j + 1) % 2) for x, y in zip(AZ, table, strict=True))
        wheel = AZ
        for i in range(j, 97, w):
            out[i] = wheel[AZ.index(table[AZ.index(pt[i])])]
            wheel = wheel[d[j] :] + wheel[: d[j]]
    assert "".join(out) == code


def reencrypt(code, key, w, pins):
    pt = key["pt"]
    assert len(pt) == len(code) == 97 and len(key["d"]) == w
    assert all(pt[i] == x for i, x in pins.items())
    if pins == PIN:
        assert check_cribs(pt) == (24, 24)
    d = [AZ.index(x) for x in key["d"]]
    assert key["max"] == max(abs((x + 13) % 26 - 13) for x in d)
    rotate(code, pt, list(full_tables(pt, key)), d, key["odd"])
    eq = bij = 0
    for s, starts in enumerate(SLOTS, 1):
        names = sorted({pt[i : i + 2] for i in starts})
        tokens = {code[i : i + 2] for i in starts}
        inverse = defaultdict(set)
        for i in starts:
            inverse[code[i : i + 2]].add(pt[i : i + 2])
        if not all(len(a) == 1 for a in inverse.values()):
            continue
        eq += s
        if len(names) != len(tokens):
            continue
        bij += s
        packed = key[str(s)]
        table = dict(zip(names, [packed[i : i + 2] for i in range(1, len(packed), 2)], strict=True))
        assert len(set(table.values())) == len(names)
        missing = sorted(set(WORDS) - set(table))
        targets = sorted(set(WORDS) - set(table.values()))
        table.update(zip(missing, targets, strict=True))
        edge = 96 if s == 1 else 0
        lone = AZ[(AZ.index(pt[edge]) + AZ.index(packed[0])) % 26]
        seq = "".join(table[pt[i : i + 2]] for i in starts)
        assert (seq + lone if s == 1 else lone + seq) == code
    assert eq == key["eq"] and bij == key["bij"]
    return int(bij & 1 != 0) + int(bij & 2 != 0)


class Audit:
    def __init__(self, c, w):
        self.c = c
        self.w = w
        self.colors = [(i + 1 + AZ.index(y)) % 2 for i, y in enumerate(c)]
        self.steps = []
        self.duplicates = repeat_list(c)
        self.calls = Counter()
        for j in range(w):
            col = list(range(j, 97, w))
            option = {}
            for step in range(-12, 14):
                # 逐次逆回転して刻字を戻し、戻し先の一致する位置対を全て数える。
                wheel = AZ
                positions = defaultdict(list)
                for i in col:
                    positions[wheel[AZ.index(c[i])]].append(i)
                    wheel = wheel[-step:] + wheel[:-step] if step else wheel
                option[step] = frozenset(
                    pair for group in positions.values() for pair in combinations(group, 2)
                )
            self.steps.append((col, option))
        self.by_mode = {}

    def candidates(self, code):
        if code not in self.by_mode:
            self.by_mode[code] = [
                {
                    y
                    for d, y in opts.items()
                    if (code[0] == "n" or (d + self.w) % 2 == 0) and (code[1] == "a" or abs(d) <= 3)
                }
                for _, opts in self.steps
            ]
        return self.by_mode[code]

    def propagate(self, mode, pins, edges=(), ne=None, branch=None):
        self.calls["visits"] += 1
        param, label = mode.split("_", 1)
        e, b = REQUIREMENTS[label]
        keys = list(ALL)

        def find(i):
            while keys[i] != i:
                keys[i] = keys[keys[i]]
                i = keys[i]
            return i

        def unite(i, k):
            l, r = find(i), find(k)
            keys[max(l, r)] = min(l, r)

        initial = {}
        for i, x in pins.items():
            unite(i, initial.setdefault(x, i))
        for s, group in enumerate(self.duplicates, 1):
            if e & s:
                for i, k in group:
                    unite(i, k)
        for i, k in edges:
            unite(i, k)
        masks = self.candidates(param) if branch is None else branch
        while True:
            root = [find(i) for i in ALL]
            fixed = {root[i]: x for i, x in pins.items()}
            if len(fixed) != len(initial):
                return None
            if param[0] == "p":
                if any(self.colors[i] != self.colors[r] for i, r in enumerate(root)):
                    return None
                if max(Counter(self.colors[i] for i in fixed).values(), default=0) > 13:
                    return None
            bad = set()
            if ne:
                a, z = (root[i] for i in ne)
                if a == z:
                    return None
                bad.update([(a, z), (z, a)])
            for s, starts in enumerate(SLOTS, 1):
                if not b & s:
                    continue
                forward = {}
                directions = [defaultdict(list), defaultdict(list)]
                for i in starts:
                    x, y = root[i], root[i + 1]
                    word = self.c[i : i + 2]
                    if (x, y) in forward:
                        if forward[x, y] != word:
                            return None
                        continue
                    forward[x, y] = word
                    for table, v, h in ((directions[0], x, y), (directions[1], y, x)):
                        for t in table[v]:
                            bad.add((t, h))
                            bad.add((h, t))
                        table[v].append(h)
            changed = False
            filtered = []
            for (positions, _), sets in zip(self.steps, masks, strict=True):
                necessary = sum(a * (a - 1) // 2 for a in Counter(root[i] for i in positions).values())
                valid = []
                for hits in sets:
                    if len(hits) < necessary:
                        continue
                    same = 0
                    for u, v in hits:
                        i, j = root[u], root[v]
                        if i == j:
                            same += 1
                        elif (i in fixed and j in fixed) or (i, j) in bad:
                            break
                    else:
                        if same == necessary:
                            valid.append(hits)
                if not valid:
                    return None
                filtered.append(valid)
                for i, j in frozenset.intersection(*valid):
                    if root[i] != root[j]:
                        unite(i, j)
                        changed = True
            if not changed:
                return root, filtered
            masks = filtered

    def reject(self, mode, pins, edges=(), ne=None):
        # 主処理が制約ソルバーで除外した指定も、同じマスの集合の分岐で追試する。
        self.calls["negative"] += 1

        def visit(branch, depth):
            result = self.propagate(mode, pins, edges, ne, branch)
            if result is None:
                return True
            _root, options = result
            candidates = [(len(items), j) for j, items in enumerate(options) if len(items) > 1]
            if not candidates or depth > 10:
                return False
            _, j = min(candidates)
            self.calls["splits"] += 1
            return all(
                visit(options[:j] + [[choice]] + options[j + 1 :], depth + 1) for choice in options[j]
            )

        assert visit(None, 0), (self.w, mode, pins, edges, ne)
