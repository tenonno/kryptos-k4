"""同じ文字順を用いる周期加算の小さな連立式を2と13に分けて検査する。"""

from itertools import combinations
from time import perf_counter


def expressions(eqs, names, rows, identity, r):
    pivot = [next(i for i, x in enumerate(row) if x) for row in eqs]
    free = [i for i in range(len(names)) if i not in pivot]
    # 平行移動は自由。多くの式に出てくる1変数を0に決める。
    origin = max(free, key=lambda i: sum(bool(row[i]) for row in eqs))
    free.remove(origin)
    forms = {x: [int(i == j) for j in free] for i, x in enumerate(names)}
    for i, row in zip(pivot, eqs):
        forms[names[i]] = [(-row[j]) % r for j in free]
    for k, row in rows.items():
        c, p = next(iter(row.items()))
        forms[k] = [(a - b) % r for a, b in zip(forms[c], forms[p])]
    forms[identity] = [0] * len(free)
    return forms, len(free)


def solve(rows, names, identity, unequal, eq2, eq13, deadline):
    """2進の解をビット集合で保ち、13進の値が同じになるたびに絞り込む。"""
    f2, n2 = expressions(eq2, names, rows, identity, 2)
    f13, n13 = expressions(eq13, names, rows, identity, 13)
    if n2 > 16 or n13 > 13:
        return None
    mask = (1 << (1 << n2)) - 1
    div = [mask // ((1 << (1 << i)) + 1) << (1 << i) for i in range(n2)]
    bits = {}
    for x, vec in f2.items():
        result = 0
        for j, v in enumerate(vec):
            if v:
                result ^= div[j]
        bits[x] = result
    forms = {}
    for x, y in list(combinations(names, 2)) + list(unequal):
        if x not in f2 or y not in f2:
            continue
        eq = tuple((a - b) % 13 for a, b in zip(f13[x], f13[y]))
        allowed = bits[x] ^ bits[y]
        if not any(eq):
            mask &= allowed
            if not mask:
                return False
        else:
            factor = pow(next(a for a in eq if a), -1, 13)
            eq = tuple(a * factor % 13 for a in eq)
            forms[eq] = forms.get(eq, mask) & allowed
    order, chosen = [], set()
    weights = [({i for i, x in enumerate(eq) if x}, z) for eq, z in forms.items()]
    for _ in range(n13):

        def value(i):
            return sum((4 if z == 0 else 1) * 10.0 ** (-len(s - chosen)) for s, z in weights if i in s)

        i = max((i for i in range(n13) if i not in chosen), key=value)
        order.append(i)
        chosen.add(i)
    groups = [[] for i in order]
    for eq, allowed in forms.items():
        j = max(i for i, col in enumerate(order) if eq[col])
        scale = -pow(eq[order[j]], -1, 13)
        coef = [(i, eq[i] * scale % 13) for i in order[:j] if eq[i]]
        groups[j].append((coef, allowed))
    current = [0] * n13
    nodes = 0

    def dfs(level, valid, scaled):
        nonlocal nodes
        nodes += 1
        if nodes % 128 == 0 and perf_counter() >= deadline:
            raise TimeoutError
        if level == n13:
            parity = (valid & -valid).bit_length() - 1
            ranks = {}
            for x in names:
                low = sum(a * b for a, b in zip(f13[x], current)) % 13
                ranks[x] = low + 13 * ((low ^ (bits[x] >> parity)) & 1)
            assert len(set(ranks.values())) == len(names)
            return ranks
        # 初めて現れる0以外の値を1に正規化する。法2の式には影響しない。
        options = [valid] * 13
        for coefs, good in groups[level]:
            val = sum(current[i] * a for i, a in coefs) % 13
            options[val] &= good
        for val in range(13) if scaled else (1, 0):
            if options[val]:
                current[order[level]] = val
                solution = dfs(level + 1, options[val], scaled or val)
                if solution:
                    return solution
        return False

    try:
        return dfs(0, mask, False)
    except TimeoutError:
        return None
