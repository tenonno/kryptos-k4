"""H249　英字連鎖と位置間の同値類を同時に満たす重みの変数消去。"""

from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np

from experiments.width_markov.constraints import (
    AZ,
    N,
    U,
    constraints,
    groups,
)

EDGES = [(j - 1, j) for j in U if j - 1 in U]
BEGIN = [j for j in U if j - 1 not in U]
FULL = list(range(N))
LIMIT = 4


def variables(code, style):
    rows, allowed = constraints(code, style)
    seen = {}
    labels = [seen.setdefault((r, y), i) for i, (r, y) in enumerate(zip(rows, code, strict=True))]
    assert all(allowed[labels[i]] == allowed[i] for i in U)
    return labels, allowed


def exchange(q, rng):
    mapping = FULL.copy()
    for b in range(2):
        g = [i for i in U if q[i] == b]
        for i, j in zip(g, rng.sample(g, len(g)), strict=True):
            mapping[i] = j
    return mapping


def arrange(labels, allowed, order, active=U):
    first = {}
    nodes = {i: first.setdefault(labels[order[i]], i) for i in active}
    alpha = {v: allowed[order[v]] for v in set(nodes.values())}
    return nodes, alpha


def schedule(nodes, alpha, alternate=False, links=EDGES):
    graph = {v: set() for v in alpha}
    for a, b in links:
        u, v = nodes[a], nodes[b]
        if u != v:
            graph[u].add(v)
            graph[v].add(u)
    result = []
    width = 0

    def heuristic(v):
        if len(alpha[v]) == 1:
            return (-1, 0, 0, v)
        adj = graph[v]
        cost = sum(1 for a, b in combinations(adj, 2) if a not in graph[b])
        size = sum(len(alpha[u]) for u in adj)
        return (len(adj), cost, size, -v) if alternate else (cost, len(adj), size, v)

    while graph:
        v = min(graph, key=heuristic)
        adj = graph.pop(v)
        result.append(v)
        if len(alpha[v]) > 1:
            width = max(width, len(adj))
        for a in adj:
            graph[a].remove(v)
            if len(alpha[v]) != 1:
                graph[a].update(adj - {a})
    return result, width


def reshape(x, src, dst):
    if src == dst:
        return x
    return x.reshape((len(x),) + tuple(x.shape[1 + src.index(v)] if v in src else 1 for v in dst))


def multiply(factors, scope):
    # 各因子の軸は消去順。先頭だけは常に異なる分割を束ねる軸。
    out = 1.0
    for axes, x in factors:
        out = out * reshape(x, axes, scope)
    return out


def combine(factors, scope):
    # 高次元配列を作らず、和を取る軸で行列積にする。
    if len(scope) <= 2:
        return multiply(factors, scope).sum(1)
    first = scope[0]
    pivot = factors[max(range(len(factors)), key=lambda j: len(factors[j][0]))][0]
    if len(pivot) == len(scope):
        return multiply(factors, scope).sum(1)
    # 消去する変数以外の軸について、同じ軸が両側に来る場合はバッチ次元に移す。
    left = [f for f in factors if all(v in pivot for v in f[0])]
    right = [f for f in factors if any(v not in pivot for v in f[0])]
    r = tuple(v for v in scope if any(v in a for a, x in right))
    common = tuple(v for v in pivot[1:] if v in r)
    a = tuple(v for v in pivot if v not in r)
    b = tuple(v for v in r if v not in pivot)

    def pack(part, axes, other):
        t = multiply(part, axes)
        t = t.transpose([0] + [1 + axes.index(v) for v in (*common, first, *other)])
        head = t.shape[: 2 + len(common)]
        return t.reshape(*head, -1), t.shape[len(head) :]

    x, sx = pack(left, pivot, a)
    y, sy = pack(right, r, b)
    z = x.swapaxes(-2, -1) @ y
    cols = common + a + b
    return z.reshape(*z.shape[:-2], *sx, *sy).transpose([0] + [1 + cols.index(v) for v in scope[1:]])


class Joint:
    def __init__(self, code, model, *, blocks=None, split=None):
        self.q, self.parts = groups(code) if split is None else split
        if blocks is None:
            self.active, self.begins, self.edges = U, BEGIN, EDGES
        else:
            self.active = [i for b in blocks for i in b]
            self.begins = [b[0] for b in blocks]
            self.edges = [(i, j) for b in blocks for i, j in pairwise(b)]
            assert len(set(self.active)) == len(self.active)
        self.matrix = model[:26] * 26
        self.start = model[-1] * 26
        self.domain = lru_cache(200)(self.make_domain)
        self.code = code

    def make_domain(self, bit, allowed):
        mask = (self.parts == bit) & np.array([x in allowed for x in AZ])
        length = mask.sum(1)
        assert length.max() == length.min() and length[0] > 0
        return np.nonzero(mask)[1].reshape(len(mask), -1)

    def compute(self, labels, allowed, order=FULL, want=(), alternate=False, naive=False):
        nodes, alpha = arrange(labels, allowed, order, self.active)
        seq, width = schedule(nodes, alpha, alternate, self.edges)
        if width > LIMIT:
            return {"width": width, "done": False}
        rank = {v: j for j, v in enumerate(seq)}
        ind = {i: rank[v] for i, v in nodes.items()}
        for i, v in nodes.items():
            assert self.q[i] == self.q[v]
        domains = [self.domain(self.q[v], alpha[v]) for v in seq]
        length = len(seq)
        edges = [[] for _ in seq]
        begins = [0] * length
        for i in self.begins:
            begins[ind[i]] += 1
        for i, j in self.edges:
            a, b = ind[i], ind[j]
            edges[min(a, b)].append((a, b))
        targets = sorted({ind[i] for i in want})
        counts = {i: np.zeros(26) for i in targets}
        chunks = {
            0: 512,
            1: 512,
            2: 512,
            3: 96 if targets or naive else 256,
            4: 6 if targets or naive else 32,
        }
        size = chunks[width]
        total = 0.0
        by_part = []
        for start in range(0, len(self.parts), size):
            sub = [d[start : start + size] for d in domains]
            B = len(sub[0])
            score = np.ones(B)
            forward = [[] for _ in seq]
            trace = []
            for i, d in enumerate(sub):
                terms = forward[i]
                local = np.full(d.shape, 1.0 / d.shape[1])
                if begins[i]:
                    local *= self.start[d] ** begins[i]
                for a, b in edges[i]:
                    if a == b:
                        local *= self.matrix[d, d]
                    else:
                        j = max(a, b)
                        m = self.matrix if a == i else self.matrix.T
                        terms.append(((i, j), m[d[:, :, None], sub[j][:, None, :]]))
                terms.append(((i,), local))
                scope = tuple(sorted({k for axes, _ in terms for k in axes}))
                # 固定位置では辺ごとに外側の変数へ渡せばよく、隣同士の辺は増えない。
                if d.shape[1] == 1:
                    for axes, factor in terms:
                        if len(axes) == 1:
                            score *= factor[:, 0]
                        else:
                            forward[axes[1]].append((axes[1:], factor[:, 0]))
                    trace.append(None)
                else:
                    if targets or naive:
                        product = multiply(terms, scope)
                        msg = product.sum(axis=1)
                        if targets:
                            product /= msg[:, None]
                            trace.append((scope, product))
                    else:
                        msg = combine(terms, scope)
                    if len(scope) == 1:
                        score *= msg
                    else:
                        forward[scope[1]].append((scope[1:], msg))
                forward[i] = None
            assert (score > 0).all() and np.isfinite(score).all()
            total += float(score.sum())
            by_part.extend(score.tolist())
            if targets:
                # 消去時に残した条件付分布と、親で計算済みの同時分布とを掛け合わせる。
                for i in range(length - 1, -1, -1):
                    d = sub[i]
                    if trace[i] is None:
                        single = score[:, None]
                    else:
                        scope, post = trace[i]
                        if len(scope) == 1:
                            post *= score[:, None]
                        else:
                            other, x = trace[scope[1]]
                            drop = tuple(k + 1 for k, v in enumerate(other) if v not in scope)
                            assert all(v in other for v in scope[1:])
                            joint = x.sum(axis=drop) if drop else x
                            post *= joint[:, None]
                        if i in targets:
                            single = post.reshape(B, d.shape[1], -1).sum(axis=2)
                    if i in targets:
                        counts[i] += np.bincount(d.ravel(), weights=single.ravel(), minlength=26)
                del trace
        assert all(abs(weights.sum() / total - 1) < 1e-9 for weights in counts.values())
        return {
            "width": width,
            "done": True,
            "score": total / len(self.parts),
            "per_part": np.array(by_part),
            "marg": {i: counts[ind[i]] / total for i in want},
        }
