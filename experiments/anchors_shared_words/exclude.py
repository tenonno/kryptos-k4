"""列の実際の送りと切片を使い、未知のマスの等号・不等号を独立に全列挙。"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from experiments.anchors_shared_columns.check_linear import legal
from experiments.anchors_two_orders.verify import rows_add
from k4.data import STD_ALPHABET as AZ


@lru_cache(None)
def differing(c):
    bits = [(AZ.index(z) + i + 1) % 2 for i, z in enumerate(c)]
    return [
        (i, j)
        for i, j in combinations(range(0, 96, 2), 2)
        if c[i : i + 2] != c[j : j + 2] and bits[i : i + 2] == bits[j : j + 2]
    ]


def deny(c, refs, mask, small):
    """公知の平文字と同一マス関係に絞った必要条件を法13で検査する。"""
    rows = {}
    steps = legal(c, refs, small)
    if steps is None:
        return True
    for z in set(mask):
        rows_add(rows, {mask.index(z): 1}, 0)
    bits = [(AZ.index(z) + i + 1) % 2 for i, z in enumerate(c)]
    by = defaultdict(dict)
    raw = []
    for i, x in enumerate(refs):
        j = i % 9
        raw.append(({j: -1, j + 9: -(i // 9)}, AZ.index(c[i])))
        k = by[x].setdefault(mask[j], i)
        if k != i:
            row = raw[k][0].copy()
            for h, v in raw[i][0].items():
                row[h] = row.get(h, 0) - v
            if not rows_add(rows, row, raw[i][1] - raw[k][1]):
                return True
    free = [j for j in range(18) if j not in rows]

    def reduce_form(terms, w):
        out = terms.copy()
        for j in sorted(rows):
            row, val = rows[j]
            k = out.pop(j, 0)
            if k:
                w += k * val
                for h, u in row.items():
                    out[h] = out.get(h, 0) - k * u
        return tuple(out.get(j, 0) % 13 for j in free) + (w % 13,)

    pos = [reduce_form(*r) for r in raw]
    forms = []
    code = {}
    unary = defaultdict(lambda: set(range(13)))
    doubles = set()

    def record(f):
        if f not in code:
            code[f] = len(forms)
            forms.append(f)
        return code[f]

    for j, values in enumerate(steps):
        unary[record(reduce_form({9 + j: 1}, 0))].intersection_update(values)
    zero = record((0,) * (len(free) + 1))
    one = record((0,) * len(free) + (1,))

    def diff(i, j):
        if bits[i] != bits[j]:
            return one
        return record(tuple((a - b) % 13 for a, b in zip(pos[i], pos[j], strict=True)))

    def match(x, y):
        if x == y:
            return zero
        if isinstance(x, str) and isinstance(y, str):
            return one
        for h, i in by[x].items():
            if h in by[y]:
                return diff(i, by[y][h])
        return None

    for x, y in combinations(by, 2):
        shared = by[x].keys() & by[y].keys()
        if isinstance(x, str) and isinstance(y, str):
            for g in shared:
                unary[diff(by[x][g], by[y][g])].discard(0)
        elif len(shared) == 2:
            a, b = [diff(by[x][g], by[y][g]) for g in ("0", "1")]
            if a != b:
                doubles.add((a, b, True))
    for i, k in combinations(range(0, len(c) - 1, 2), 2):
        if c[i : i + 2] == c[k : k + 2] or bits[i : i + 2] != bits[k : k + 2]:
            continue
        a = match(refs[i], refs[k])
        if a in (None, one):
            continue
        b = match(refs[i + 1], refs[k + 1])
        if b not in (None, one):
            doubles.add((a, b, False))
    slots = [record(f) for f in pos]
    terms = [tuple((j, v) for j, v in enumerate(f[:-1]) if v) for f in forms]
    weights = Counter(j for key in unary for j, v in terms[key])
    choices = [steps[j - 9] if j >= 9 else range(13) for j in free]
    order = sorted(range(len(free)), key=lambda j: (len(choices[j]), -weights[j]))
    heads = {j: i + 1 for i, j in enumerate(order)}
    test = [[] for _ in range(1 + len(free))]

    def layer(key):
        return max((heads[j] for j, v in terms[key]), default=0)

    def value(key, values):
        return (forms[key][-1] + sum(values[j] * a for j, a in terms[key])) % 13

    for key, allowed in unary.items():
        if len(allowed) < 13:
            test[layer(key)].append((key, allowed, None, None))
    for a, b, same in sorted(doubles):
        test[max(layer(a), layer(b))].append((a, None, b, same))
    limit = 200000
    vals = [0] * len(free)
    digraphs = differing(c)

    def completion_forbidden(root, occupied):
        # 2表の同じ平文字同士を対応させる。既に両側を使う文字は除き、
        # 片側しかない文字と空欄を偶奇別に一対一に結べるかを直接調べる。
        sides = defaultdict(set)
        parity = {}
        for (g, x), (q, _) in occupied.items():
            sides[x].add(g)
            parity[x] = q
        left = set()
        right = set()
        for g, pool in (("0", left), ("1", right)):
            for q in (0, 1):
                here = [x for x, gs in sides.items() if g in gs and parity[x] == q]
                pool.update(x for x in here if len(sides[x]) == 1)
                for i in range(len(here), 13):
                    u = (g, q, i)
                    parity[u] = q
                    pool.add(u)
        if not left:
            return False
        opts = {
            x: {
                y
                for y in right
                if parity[x] == parity[y] and not (isinstance(x, str) and isinstance(y, str))
            }
            for x in left
        }
        incompatible = defaultdict(set)

        def equal(x, y):
            if x == y:
                return True
            if y in left:
                x, y = y, x
            if x in opts and y in opts[x]:
                return (x, y)
            return False

        label = [root(x) for x in refs]
        for i, j in digraphs:
            a = equal(label[i], label[j])
            if a is False:
                continue
            b = equal(label[i + 1], label[j + 1])
            if b is False:
                continue
            if a is True and b is True:
                return True
            if a is True or b is True or a == b:
                x, y = b if a is True else a
                opts[x].discard(y)
            else:
                incompatible[a].add(b)
                incompatible[b].add(a)

        def blocked(rows):
            nonlocal limit
            limit -= 1
            if not rows or limit < 0:
                return False
            x = min(rows, key=lambda u: len(rows[u]))
            for y in rows[x]:
                rest = {z: v - {y} for z, v in rows.items() if z != x}
                for z, w in incompatible[x, y]:
                    if z in rest:
                        rest[z].discard(w)
                if not blocked(rest):
                    return False
            return True

        return blocked(opts)

    def conflict():
        # 割当後に初めて見える等号を推移的に閉じる。
        token = {}
        roots = {x: x for x in by}

        def root(x):
            while x != roots[x]:
                x = roots[x]
            return x

        for i, x in enumerate(refs):
            rank = (mask[i % 9], bits[i], value(slots[i], vals))
            a = root(token.setdefault(rank, x))
            b = root(x)
            if a != b:
                if isinstance(a, str) and isinstance(b, str):
                    return True
                if isinstance(a, str):
                    a, b = b, a
                roots[a] = b
        occupied = {}
        for (g, q, r), x in token.items():
            if occupied.setdefault((g, root(x)), (q, r)) != (q, r):
                return True
        pairs = {}
        for i in range(0, len(c) - 1, 2):
            pair = (root(refs[i]), root(refs[i + 1]))
            if pairs.setdefault(pair, c[i : i + 2]) != c[i : i + 2]:
                return True
        return completion_forbidden(root, occupied)

    def visit(depth):
        nonlocal limit
        limit -= 1
        if limit < 0:
            return False
        for a, allowed, b, same in test[depth]:
            t = value(a, vals)
            if allowed is not None:
                if t not in allowed:
                    return True
            elif same:
                if bool(t) != bool(value(b, vals)):
                    return True
            elif not t and not value(b, vals):
                return True
        if depth == len(free):
            return conflict()
        j = order[depth]
        for k in choices[j]:
            vals[j] = k
            if not visit(depth + 1):
                return False
        return True

    return visit(0)
