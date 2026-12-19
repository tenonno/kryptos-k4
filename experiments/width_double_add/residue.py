"""H240　共通表で単元を支点にできる場合の有限な部分配置による補足判定。"""

from math import gcd

from .fixed import MAX_NODES
from .keys import AZ, M, packet


def reduce(rows, n):
    """26の単元を支点とする。解を保ったまま各未知数を自由変数で表す。"""
    pivots = {}
    for vec in rows:
        v = vec[:]
        for j, old in pivots.items():
            if v[j]:
                v = [(a - v[j] * b) % M for a, b in zip(v, old)]
        if not any(v):
            continue
        k = next((i for i, z in enumerate(v) if gcd(z, M) == 1), None)
        if k is None:
            return None
        pivots[k] = [(a * pow(v[k], -1, M)) % M for a in v]
    free = [i for i in range(n) if i not in pivots]
    result = {j: tuple(int(h == j) for h in free) for j in free}
    for j, old in reversed(list(pivots.items())):
        result[j] = tuple(
            -sum(a * result[i][h] for i, a in enumerate(old) if i != j and a) % M
            for h in range(len(free))
        )
    return [result[j] for j in range(n)]


def choose(vectors, first):
    # 残る自由変数1個を決めて直ちに決まる番号の多い方向から割り当てる。
    width = len(vectors[0])
    converted = [[] for _ in vectors]
    for k in range(width):
        seen = {}
        for row in vectors if k else [vectors[first]]:
            j = next((h for h, t in enumerate(row) if gcd(t, M) == 1), None)
            if j is None:
                continue
            w = tuple((a * pow(row[j], -1, M)) % M for a in row)
            seen[w] = seen.get(w, 0) + 1
        if not seen:
            return None
        axis = max(seen, key=seen.get)
        j = next(h for h, t in enumerate(axis) if gcd(t, M) == 1)
        reduced = []
        for record, row in zip(converted, vectors):
            record.append(row[j])
            reduced.append(tuple((a - row[j] * b) % M for a, b in zip(row, axis)))
        vectors = reduced
    assert not any(any(v) for v in vectors)
    return [tuple(row) for row in converted]


def solve(st):
    yindex = {a: AZ.index(a) for a in AZ}
    n = M + len(st.rows)
    eq = []
    for j, row in enumerate(st.rows):
        for t, y in row.items():
            if t not in st.fixed:
                continue
            v = [0] * n
            v[yindex[st.fixed[t]]] = v[M + j] = 1
            v[yindex[y]] -= 1
            eq.append(v)
    # 全番号の平行移動と法26の単元倍を除く。最大の行で非零が確実な鍵を選ぶ。
    eligible = [
        j
        for j, row in enumerate(st.rows)
        if any(t in st.fixed and st.fixed[t] != y for t, y in row.items())
    ]
    if not eligible:
        return "limit", 0, None
    head = max(eligible, key=lambda j: len(st.rows[j]))
    # 最大の行の固定平文字に出現回数が多い文字があればその番号を0にする。
    origin = max((st.fixed[t] for t in st.rows[head] if t in st.fixed), key=st.source.c.count)
    eq.append([int(i == yindex[origin]) for i in range(n)])
    basis = reduce(eq, n)
    if basis is None:
        return "limit", 0, None
    rows = [(j, y, t) for j, row in enumerate(st.rows) for t, y in row.items()]
    expressions = basis + [
        tuple((a - b) % M for a, b in zip(basis[yindex[y]], basis[M + j])) for j, y, t in rows
    ]
    vectors = choose(expressions, M + head)
    if vectors is None:
        return "limit", 0, None
    d = len(vectors[0])
    assigned = [0] * d

    def value(v):
        return sum(a * b for a, b in zip(v, assigned)) % M

    sets = [[[] for _ in range(3)] for _ in range(d)]
    for i, v in enumerate(vectors):
        if M <= i < n:
            continue
        branch = max((j for j, x in enumerate(v) if x), default=0)
        if i < M:
            sets[branch][0].append(v)
        else:
            sets[branch][1 + st.tags[rows[i - n][2]]].append(v)
    count = 0

    def walk(h, names, zero, one):
        nonlocal count
        if h == d:
            out = "".join(sorted(AZ, key=lambda a: value(vectors[yindex[a]])))
            key = [value(vectors[M + j]) for j in st.key]
            w = packet(st.source.c, out, out, key)
            return w
        blocks = [[(value(v) - v[h] * assigned[h], v[h]) for v in vs] for vs in sets[h]]
        for a in (1, 2, 13) if not h else range(M):
            if count == MAX_NODES:
                raise OverflowError
            count += 1
            nm, z, o = names, zero, one
            for b, k in blocks[0]:
                mask = 1 << ((b + k * a) % M)
                if nm & mask:
                    break
                nm |= mask
            else:
                for b, k in blocks[1]:
                    z |= 1 << ((b + k * a) % M)
                if z & o or z.bit_count() > 13:
                    continue
                for b, k in blocks[2]:
                    o |= 1 << ((b + k * a) % M)
                if z & o or o.bit_count() > 13:
                    continue
                assigned[h] = a
                result = walk(h + 1, nm, z, o)
                if result:
                    return result
        return None

    try:
        example = walk(0, 0, 0, 0)
    except OverflowError:
        return "limit", count, None
    if example:
        return "units_yes", count, example
    basis = vectors[:M] + [vectors[M + j] for j in st.key]
    return "units_no", count, {"origin": origin, "basis": basis}
