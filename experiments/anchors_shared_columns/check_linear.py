"""直接法13に射影し、各列の切片・実際の送りを代入消去して除外を照合する。"""

from itertools import combinations

from k4.data import STD_ALPHABET as AZ

L = 9
MOD = 13


def common_inputs(c, known, links):
    # 数値は未確定の平文字、文字列は特定の平文字を表す。
    refs = [known.get(i, i) for i in range(len(c))]
    start = {}
    for i in range(0, len(c) - 1, 2):
        j = start.setdefault(c[i : i + 2], i)
        if i != j:
            links.extend([(i, j), (i + 1, j + 1)])
    if not merge(refs, links):
        return None
    return refs


def merge(names, equal):
    for i, j in equal:
        x, y = names[i], names[j]
        if x == y:
            continue
        if isinstance(x, str):
            if isinstance(y, str):
                return False
            x, y = y, x
        names[:] = [y if v == x else v for v in names]
    return True


def admissible(c, refs):
    tags = {}
    seen = {}
    for i, x in enumerate(refs):
        q = (AZ.index(c[i]) + i + 1) % 2
        if tags.setdefault(x, q) != q:
            return False
        if i % 2 == 1:
            code = c[i - 1 : i + 1]
            if seen.setdefault((refs[i - 1], x), code) != code:
                return False
    return True


def legal(c, refs, small):
    possibilities = []
    for j in range(L):
        options = []
        for d in (1, 3, 23, 25) if small else range(1, 26, 2):
            pos = {}
            for i in range(j, len(c), L):
                num = (AZ.index(c[i]) - (i // L) * d) % 26
                if pos.setdefault(refs[i], num) != num:
                    break
            else:
                known = [n for x, n in pos.items() if isinstance(x, str)]
                if len(set(known)) == len(known):
                    options.append(d % MOD)
        if not options:
            return None
        possibilities.append(options)
    return possibilities


def projection(c, refs, mask, opts, pins):
    # 残差に現れる文字番号の差を逐次代入。定数が先頭、切片と送りが交互。
    expressions = []
    size = 2 * L + 1
    for i, y in enumerate(c):
        row = [0] * size
        row[0] = AZ.index(y) % MOD
        row[1 + 2 * (i % L)] = -1
        row[2 + 2 * (i % L)] = -(i // L)
        expressions.append(row)
    equations = []
    for group in set(mask):
        v = [0] * size
        v[1 + 2 * mask.index(group)] = 1
        equations.append(v)
    for k, choices in enumerate(opts):
        if len(choices) == 1:
            pins = pins + [(2 * k + 2, choices[0])]
    for j, value in pins:
        v = [0] * size
        v[0] = -value
        v[j] = 1
        equations.append(v)
    first = {}
    for i, x in enumerate(refs):
        j = first.setdefault((mask[i % L], x), i)
        if i != j:
            equations.append([a - b for a, b in zip(expressions[i], expressions[j], strict=True)])
    rules = []
    order = list(range(1, size, 2)) + list(range(2, size, 2))

    def reduce_row(v):
        for j, r in rules:
            if v[j]:
                t = v[j]
                v = [(x - t * y) % MOD for x, y in zip(v, r, strict=True)]
        return [x % MOD for x in v]

    for v in equations:
        v = reduce_row(v)
        j = next((k for k in order if v[k]), None)
        if j is None:
            if v[0]:
                return None
        else:
            f = pow(v[j], -1, MOD)
            rules.append((j, [x * f % MOD for x in v]))
    free = []
    for j in reversed(order):
        v = [0] * size
        v[j] = 1
        final = reduce_row(v)
        available = opts[j // 2 - 1] if j % 2 == 0 else range(MOD)
        if final == v:
            free.append((j, available))
        elif not any(final[1:]) and final[0] not in available:
            return None
    grouped = {}
    more = []
    for i, row in enumerate(expressions):
        key = (mask[i % L], (i + AZ.index(c[i])) % 2, tuple(reduce_row(row)))
        j = grouped.setdefault(key, i)
        if refs[i] != refs[j]:
            more.append((i, j))
    return more, free


def reason(c, refs, mask, small, pins=(), hold=False):
    """返値0は矛盾。全枝を検査できなければ例外で止める。"""
    if refs is None:
        return 0
    refs = refs.copy()
    pins = list(pins)
    while True:
        if not admissible(c, refs):
            return 0
        opts = legal(c, refs, small)
        if opts is None:
            return 0
        answer = projection(c, refs, mask, opts, pins)
        if answer is None:
            return 0
        same, free = answer
        if not same:
            break
        if not merge(refs, same):
            return 0
    if hold:
        return refs
    assert free, (c, mask, small, refs, pins)
    j, choices = min(free, key=lambda z: (z[0] % 2, len(z[1]), z[0]))
    for value in choices:
        assert not reason(c, refs, mask, small, [*pins, (j, value)])
    return 0


def column_exclusion(c, refs, small):
    if refs is None:
        return True
    refs = refs.copy()
    while True:
        if not admissible(c, refs):
            return True
        opts = legal(c, refs, small)
        if opts is None:
            return True
        equal = []
        for k, steps in enumerate(opts):
            for i, j in combinations(range(k, len(c), L), 2):
                if (
                    refs[i] != refs[j]
                    and (i + AZ.index(c[i]) - j - AZ.index(c[j])) % 2 == 0
                    and all(
                        (AZ.index(c[j]) - AZ.index(c[i]) - s * ((j - i) // L)) % MOD == 0 for s in steps
                    )
                ):
                    equal.append((i, j))
        if not equal:
            return False
        if not merge(refs, equal):
            return True
