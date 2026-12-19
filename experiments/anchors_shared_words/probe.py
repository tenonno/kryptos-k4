"""H200・H216　伝播後の各既知マスの順位を前計算し、名前の衝突する自由変数を早く除く。"""

from collections import defaultdict
from itertools import combinations

from experiments.anchors_shared_columns.algebra import fixed, reduce_line, subtract


def inspect(st, rng):
    # 送りの範囲と既知の平文順位の単射性だけから除外できる枝を数える。
    order = sorted(st.open, key=lambda e: (e[0] < 9, len(e[1]), e[0]))
    domains = [list(z) for j, z in order]
    for choices in domains:
        rng.shuffle(choices)

    def form(v):
        row = reduce_line(v, st.rows)
        return [row[j] for j, _ in order] + [row[-1]]

    constraints = [[] for _ in range(len(order) + 1)]

    def constrain(f, allowed):
        terms = [(i, v) for i, v in enumerate(f[:-1]) if v]
        idx = terms[-1][0] + 1 if terms else 0
        constraints[idx].append((f[-1], terms, allowed))

    for j, z in enumerate(st.dsets):
        if len(z) != 13:
            constrain(form(fixed(j + 9, 0)), z)
    cells = defaultdict(list)
    for i, _ in st.fixed_cells:
        cells[st.g[i], st.p.bits[i]].append(form(st.p.forms[i]))
    for group in cells.values():
        for u, v in combinations(group, 2):
            constrain(subtract(u, v), range(1, 13))
    # 一つでも未解決の代入が残る場合、全体を除外せず従来の判定器に渡す。
    values = [0] * len(order)
    budget = 35000
    calls = 0

    def dfs(depth):
        nonlocal budget, calls
        budget -= 1
        if budget < 0 or calls >= 160:
            return None
        for c, terms, allowed in constraints[depth]:
            if (c + sum(v * values[k] for k, v in terms)) % 13 not in allowed:
                return False
        if depth == len(order):
            vec = [0] * 18
            for k, (j, _) in enumerate(order):
                vec[j] = values[k]
            for j, c, entries in st.computed:
                vec[j] = (c - sum(vec[k] * v for k, v in entries)) % 13
            calls += 1
            return st.materialize(vec, rng)
        pending = False
        for z in domains[depth]:
            values[depth] = z
            model = dfs(depth + 1)
            if model or budget < 0 or calls >= 160:
                return model
            pending |= model is None
        return None if pending else False

    return dfs(0)
