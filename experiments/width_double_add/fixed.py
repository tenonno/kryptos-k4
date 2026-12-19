"""H240　刻字表を指定し、同じ平文番号をもつ位置から鍵の差を解く。"""

from collections import defaultdict
from random import Random

from .keys import SEED, J, M, N, P, packet, restore

MAX_NODES = 1_000_000


def layout(st, y):
    # 頂点は位相ごとの負の加算量。連結成分中ではどの二頂点の差も指定される。
    c = st.source.c
    ids = [st.key[i % P] for i in J]
    graph = defaultdict(list)
    rep = {}
    for i, t in enumerate(st.roots):
        j = rep.setdefault(t, i)
        u, v = ids[i], ids[j]
        d = (y.index(c[i]) - y.index(c[j])) % M
        graph[u].append((v, d))
        graph[v].append((u, -d))
    comps = []
    off = {}
    for u in range(len(st.rows)):
        if u in off:
            continue
        off[u] = 0
        todo = [u]
        group = []
        while todo:
            v = todo.pop()
            group.append(v)
            for a, b in graph[v]:
                d = (off[v] + b) % M
                if a not in off:
                    off[a] = d
                    todo.append(a)
                elif off[a] != d:
                    return None
        comps.append([i for i in J if ids[i] in group])
    comps.sort(key=len, reverse=True)
    return comps, [(y.index(z) + off[ids[i]]) % M for i, z in enumerate(c)]


def prepare(st, y, x=None):
    info = layout(st, y)
    if info is None:
        return "cycle"
    comps, bases = info
    given = st.source.known
    # 1成分内部で同じ番号・同じ名前の平文字は平行移動後も同じ。
    labels = {}
    expected = {}
    parts = []
    for h, comp in enumerate(comps):
        tags = {}
        known = {}
        shift = None
        for i in comp:
            t = st.tags[st.roots[i]]
            j = bases[i]
            if tags.setdefault(j, t) != t:
                return "tag"
            if i in given:
                if known.setdefault(j, given[i]) != given[i]:
                    return "known"
                if x:
                    d = (x.index(given[i]) - j) % M
                    if shift is not None and shift != d:
                        return "plain"
                    shift = d
        for i in comp:
            j = bases[i]
            labels[i] = h, j
            if j in known:
                expected[i] = known[j]
            elif x and shift is not None:
                expected[i] = x[(j + shift) % M]
        if max(sum(a == t for a in tags.values()) for t in (0, 1)) > 13:
            return "capacity"
        if not x and not h:
            shift = 0
        opts = []
        for d in range(M) if shift is None else [shift]:
            zeros, ones = [sum(1 << ((j + d) % M) for j, a in tags.items() if a == t) for t in (0, 1)]
            names = sum(1 << ((j + d) % M) for j in known)
            assignment = [(i, (bases[i] + d) % M) for i in comp]
            opts.append((zeros, ones, names, assignment))
        parts.append(opts)
    for s in (0, 1):
        seen = {}
        for i in range(s, N - 1, 2):
            a, b = labels[i], labels[i + 1]
            block = st.source.c[i : i + 2]
            if seen.setdefault((a, b), block) != block:
                return "digraph"
    return expected, parts


def search(st, y, x, parts, accept):
    c = st.source.c
    given = st.source.known
    rng = Random(str((SEED, c, sorted(given.items()), y, x)))
    # 二つの番号が決まった時点で、別の刻字対が同じ番号対に写ることを除く。
    stages = {i: h for h, opts in enumerate(parts) for i, _ in opts[0][-1]}
    ends = defaultdict(list)
    for s in (0, 1):
        seen = set()
        for i in range(s, N - 1, 2):
            pair = c[i : i + 2]
            if pair in seen:
                continue
            seen.add(pair)
            ends[max(stages[i], stages[i + 1])].append(i)
    ranks = [None] * N
    nodes = 0
    valid = 0

    def walk(h, z, o, n, seen):
        nonlocal nodes, valid
        if h == len(parts):
            k = [(y.index(c[i]) - ranks[i]) % M for i in range(P)]
            mapping = {ranks[i]: a for i, a in given.items()}
            table = x or restore(list(mapping), list(mapping.values()), rng)
            proof = packet(c, table, y, k)
            assert proof and all(proof["pt"][i] == a for i, a in given.items())
            valid += 1
            if accept(proof):
                return "covered"
            return "restart" if restart else None
        for zeros, ones, letters, group in parts[h]:
            if nodes >= MAX_NODES:
                return "limit"
            nodes += 1
            if z & ones or o & zeros or n & letters:
                continue
            if (z | zeros).bit_count() > 13 or (o | ones).bit_count() > 13:
                continue
            for i, r in group:
                ranks[i] = r
            added = {(i % 2, ranks[i], ranks[i + 1]) for i in ends[h]}
            if len(added) != len(ends[h]) or added & seen:
                continue
            answer = walk(h + 1, z | zeros, o | ones, n | letters, seen | added)
            if answer:
                return answer
        return None

    for restart in range(24, -1, -1):
        for opts in parts:
            rng.shuffle(opts)
        status = walk(0, 0, 0, 0, set()) or "exhaustive"
        if status != "restart":
            break
    return status, nodes, valid
